# ============================================================================
# PosterCut AI - Google Colab Free T4 GPU Backend Runner
# Copy-paste this ENTIRE code into ONE cell in Google Colab and click Play ▶
# ============================================================================

# 1. Install dependencies & Cloudflare Tunnel (No account/token needed!)
!pip install -q fastapi uvicorn python-multipart transformers timm einops kornia safetensors accelerate pillow numpy
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null 2>&1

# 2. Create main.py with egeorcun/lucida + 300 DPI transparent PNG export
main_py_code = """
import io
import time
import logging
from typing import Dict, Optional

import numpy as np
import torch
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from PIL import Image, ImageFilter, ImageOps
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("postercut-ai")

app = FastAPI(title="PosterCut AI Backend (Lucida)", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time-Ms", "X-Model-Used", "X-Device-Used", "X-Inference-Engine"],
)

SUPPORTED_MODELS: Dict[str, Dict[str, object]] = {
    "lucida": {
        "repo_id": "egeorcun/lucida",
        "name": "Lucida (egeorcun/lucida)",
        "resolution": 1024,
    },
    "birefnet-hr": {
        "repo_id": "ZhengPeng7/BiRefNet_HR",
        "name": "BiRefNet-HR (2048px)",
        "resolution": 2048,
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
_MODEL_CACHE: Dict[str, torch.nn.Module] = {}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024


def get_model(model_key: str) -> torch.nn.Module:
    if model_key not in SUPPORTED_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model '{model_key}'")
    if model_key not in _MODEL_CACHE:
        repo_id = str(SUPPORTED_MODELS[model_key]["repo_id"])
        logger.info("Loading '%s' onto %s (%s)...", repo_id, DEVICE, DTYPE)
        model = AutoModelForImageSegmentation.from_pretrained(repo_id, trust_remote_code=True)
        model.to(DEVICE)
        if DTYPE == torch.float16:
            model.half()
        model.eval()
        _MODEL_CACHE[model_key] = model
        logger.info("Model '%s' ready!", repo_id)
    return _MODEL_CACHE[model_key]


def predict_soft_alpha(image_rgb: Image.Image, model_key: str) -> np.ndarray:
    model = get_model(model_key)
    res = int(SUPPORTED_MODELS[model_key]["resolution"])
    orig_w, orig_h = image_rgb.size

    preprocess = transforms.Compose([
        transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    input_tensor = preprocess(image_rgb).unsqueeze(0).to(DEVICE)
    if DTYPE == torch.float16:
        input_tensor = input_tensor.half()

    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
        alpha_small = logits.sigmoid().float().cpu().squeeze().numpy()

    alpha_pil = Image.fromarray(np.clip(alpha_small * 255.0, 0, 255).astype(np.uint8), mode="L")
    alpha_full = alpha_pil.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    return np.asarray(alpha_full, dtype=np.float32) / 255.0


def apply_manual_override_mask(alpha: np.ndarray, override_bytes: bytes) -> np.ndarray:
    orig_h, orig_w = alpha.shape
    override_img = Image.open(io.BytesIO(override_bytes)).convert("RGBA")
    if override_img.size != (orig_w, orig_h):
        override_img = override_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    ov = np.asarray(override_img, dtype=np.float32) / 255.0
    mask_strength = ov[:, :, 3]
    keep_strength = ov[:, :, 1] * mask_strength
    remove_strength = ov[:, :, 0] * mask_strength

    out = alpha.copy()
    out = np.maximum(out, keep_strength)
    out = out * (1.0 - remove_strength)
    return np.clip(out, 0.0, 1.0)


def decontaminate_edge_fringe(rgb_u8: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    rgb = rgb_u8.astype(np.float32)
    fg_weight = np.clip((alpha - 0.5) * 2.0, 0.0, 1.0)
    fg_img = Image.fromarray(np.clip(rgb * fg_weight[:, :, None], 0, 255).astype(np.uint8))
    fg_blur = np.asarray(fg_img.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32)

    w_img = Image.fromarray(np.clip(fg_weight * 255.0, 0, 255).astype(np.uint8), mode="L")
    w_blur = np.asarray(w_img.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32) / 255.0

    est_fg = fg_blur / np.maximum(w_blur[:, :, None], 1e-4)
    edge_band = ((alpha > 0.03) & (alpha < 0.85)).astype(np.float32) * (1.0 - alpha)
    blend = np.clip(edge_band * 0.55, 0.0, 0.55)[:, :, None]

    cleaned = rgb * (1.0 - blend) + est_fg * blend
    return np.clip(cleaned, 0, 255).astype(np.uint8)


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "service": "PosterCut AI FastAPI Backend (Colab GPU)",
        "primary_model": "egeorcun/lucida",
        "loaded_models": list(_MODEL_CACHE.keys()),
        "available_models": list(SUPPORTED_MODELS.keys()),
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "gpu_accelerated": DEVICE.type == "cuda",
    }


@app.post("/api/remove-bg")
async def remove_background(
    file: UploadFile = File(...),
    model: str = Form("lucida"),
    preserve_soft_alpha: bool = Form(True),
    decontaminate: bool = Form(False),
    override_mask: Optional[UploadFile] = File(None),
):
    start_time = time.perf_counter()
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")

    try:
        orig_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        rgb_np = np.asarray(orig_img, dtype=np.uint8)

        alpha = predict_soft_alpha(orig_img, model)
        if not preserve_soft_alpha:
            alpha = np.where(alpha >= 0.5, 1.0, 0.0).astype(np.float32)

        if override_mask is not None:
            ov_bytes = await override_mask.read()
            if ov_bytes:
                alpha = apply_manual_override_mask(alpha, ov_bytes)

        out_rgb = decontaminate_edge_fringe(rgb_np, alpha) if decontaminate else rgb_np
        alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

        rgba = np.dstack([out_rgb, alpha_u8])
        output_image = Image.fromarray(rgba, mode="RGBA")

        buffer = io.BytesIO()
        output_image.save(buffer, format="PNG", compress_level=6, dpi=(300, 300))
        png_bytes = buffer.getvalue()

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
        repo_id = str(SUPPORTED_MODELS[model]["repo_id"])

        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Process-Time-Ms": str(elapsed_ms),
                "X-Model-Used": repo_id,
                "X-Device-Used": str(DEVICE),
                "X-Inference-Engine": "PyTorch/Transformers",
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Lucida background removal failed")
        raise HTTPException(status_code=500, detail=f"AI inference failed: {str(exc)}")
"""

with open("main.py", "w", encoding="utf-8") as f:
    f.write(main_py_code.strip())

# 3. Start FastAPI server in the background & expose a public URL via Cloudflare Tunnel
import subprocess, time, re

server_proc = subprocess.Popen(
    ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
time.sleep(3)

tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://localhost:8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

print("Starting PosterCut AI Server on Free T4 GPU...")
for line in tunnel_proc.stdout:
    match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
    if match:
        public_url = match.group(0)
        print("\n" + "=" * 60)
        print("POSTERCUT AI BACKEND IS LIVE!")
        print("Copy this URL and paste it in your React app:")
        print(f"  >>>  {public_url}  <<<")
        print("=" * 60 + "\n")
        print("Keep this Colab tab open while using PosterCut AI.")
        break
