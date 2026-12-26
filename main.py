"""
PosterCut AI - Production FastAPI Backend
Primary AI Engine: Lucida (egeorcun/lucida) — a BiRefNet_HR fine-tune specifically
trained to preserve poster typography, numbers, logos, illustrations, soft shadows,
glows, gradients, transparency, and print/graphic design elements.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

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

# Configure structured logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("postercut-ai")

app = FastAPI(
    title="PosterCut AI Backend (Lucida)",
    description="Intelligent Poster Background Removal API powered by egeorcun/lucida + FastAPI",
    version="2.0.0",
)

# Enable CORS so the React frontend can communicate with this server seamlessly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time-Ms", "X-Model-Used", "X-Device-Used", "X-Inference-Engine"],
)

# Supported Hugging Face AI segmentation models
SUPPORTED_MODELS: Dict[str, Dict[str, object]] = {
    "lucida": {
        "repo_id": "egeorcun/lucida",
        "name": "Lucida (egeorcun/lucida)",
        "resolution": 1024,
        "description": "Primary poster model: preserves typography, numbers, logos, illustrations, gradients, soft shadows & glow.",
    },
    "birefnet-hr": {
        "repo_id": "ZhengPeng7/BiRefNet_HR",
        "name": "BiRefNet-HR (2048px)",
        "resolution": 2048,
        "description": "High-resolution general segmentation for solid physical products and photography.",
    },
}

# Detect best available compute device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DTYPE = torch.float16
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    DTYPE = torch.float32
else:
    DEVICE = torch.device("cpu")
    DTYPE = torch.float32

_MODEL_CACHE: Dict[str, torch.nn.Module] = {}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB limit


def get_model(model_key: str) -> torch.nn.Module:
    """Lazily load and cache the Hugging Face segmentation model."""
    if model_key not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{model_key}'. Choose from: {list(SUPPORTED_MODELS.keys())}",
        )
    if model_key not in _MODEL_CACHE:
        repo_id = str(SUPPORTED_MODELS[model_key]["repo_id"])
        logger.info("Loading Hugging Face model '%s' onto %s (%s)...", repo_id, DEVICE, DTYPE)
        model = AutoModelForImageSegmentation.from_pretrained(
            repo_id,
            trust_remote_code=True,
        )
        model.to(DEVICE)
        if DTYPE == torch.float16:
            model.half()
        model.eval()
        _MODEL_CACHE[model_key] = model
        logger.info("Model '%s' ready.", repo_id)
    return _MODEL_CACHE[model_key]


def predict_soft_alpha(image_rgb: Image.Image, model_key: str) -> np.ndarray:
    """
    Run real neural network inference and return a continuous float32 alpha matte
    in [0.0, 1.0] resized back to the exact original (H, W) dimensions.
    """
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
    """
    Apply user-painted Keep/Remove brush overrides onto the predicted soft alpha:
      - Green channel > 128 (Keep Brush): forces alpha -> 1.0
      - Red channel   > 128 (Remove Brush): forces alpha -> 0.0
    """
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
    """
    Optional subtle edge-only color decontamination.
    Preserves interior original RGB (typography, gradients, illustrations) untouched
    while reducing background color halo strictly along semi-transparent boundaries.
    """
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
    """Health check endpoint used by the React frontend to verify Lucida backend status."""
    return {
        "status": "ok",
        "service": "PosterCut AI FastAPI Backend",
        "primary_model": "egeorcun/lucida",
        "loaded_models": list(_MODEL_CACHE.keys()),
        "available_models": list(SUPPORTED_MODELS.keys()),
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "gpu_accelerated": DEVICE.type in ("cuda", "mps"),
    }


@app.get("/api/models")
async def list_models():
    """Return metadata for all supported AI background removal models."""
    return {"models": SUPPORTED_MODELS}


@app.post("/api/remove-bg")
async def remove_background(
    file: UploadFile = File(...),
    model: str = Form("lucida"),
    preserve_soft_alpha: bool = Form(True),
    decontaminate: bool = Form(False),
    override_mask: Optional[UploadFile] = File(None),
):
    """
    Remove poster background using egeorcun/lucida (default) or birefnet-hr.
    Preserves original full-resolution RGB details and continuous soft alpha channel.
    Returns a lossless 32-bit transparent PNG with 300 DPI metadata.
    """
    start_time = time.perf_counter()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 25 MB size limit.")

    try:
        orig_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        rgb_np = np.asarray(orig_img, dtype=np.uint8)

        # 1. Real neural inference (continuous soft alpha in [0, 1])
        alpha = predict_soft_alpha(orig_img, model)

        # Optional crisp threshold if user disables soft alpha (off by default for posters)
        if not preserve_soft_alpha:
            alpha = np.where(alpha >= 0.5, 1.0, 0.0).astype(np.float32)

        # 2. Apply optional manual Keep/Remove override mask
        if override_mask is not None:
            ov_bytes = await override_mask.read()
            if ov_bytes:
                alpha = apply_manual_override_mask(alpha, ov_bytes)

        # 3. Preserve original RGB details (optional edge-only decontamination)
        out_rgb = decontaminate_edge_fringe(rgb_np, alpha) if decontaminate else rgb_np
        alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

        rgba = np.dstack([out_rgb, alpha_u8])
        output_image = Image.fromarray(rgba, mode="RGBA")

        buffer = io.BytesIO()
        # Added dpi=(300, 300) for DTF print metadata
        output_image.save(buffer, format="PNG", compress_level=6, dpi=(300, 300))
        png_bytes = buffer.getvalue()

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
        repo_id = str(SUPPORTED_MODELS[model]["repo_id"])
        logger.info("Processed %s with %s on %s in %sms", file.filename, repo_id, DEVICE, elapsed_ms)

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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
