import gc
import io
import os
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image

app = FastAPI(title="Lightweight Background Remover")

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/u2netp.onnx")
MAX_IMAGE_DIM = 1024
MODEL_INPUT_SIZE = (320, 320)

sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=sess_options,
    providers=["CPUExecutionProvider"],
)
input_name = session.get_inputs()[0].name


def preprocess(image: Image.Image) -> np.ndarray:
    img = image.resize(MODEL_INPUT_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def postprocess(pred: np.ndarray, target_size: tuple[int, int]) -> Image.Image:
    mask = pred[0, 0, :, :]
    ma, mi = mask.max(), mask.min()
    mask = (mask - mi) / (ma - mi + 1e-8)
    mask = (mask * 255).astype(np.uint8)
    return Image.fromarray(mask, mode="L").resize(target_size, Image.Resampling.LANCZOS)


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Background Remover</title>
        <style>
            body { font-family: sans-serif; max-width: 500px; margin: 50px auto; text-align: center; }
            button { padding: 10px 20px; margin-top: 15px; cursor: pointer; }
            img { max-width: 100%; margin-top: 20px; border: 1px dashed #ccc; }
        </style>
    </head>
    <body>
        <h2>Background Remover</h2>
        <input type="file" id="fileInput" accept="image/*" /><br/>
        <button onclick="upload()">Remove Background</button>
        <p id="status"></p>
        <img id="result" style="display:none;" />
        <br/><a id="download" style="display:none;" download="no-bg-300dpi.png">Download PNG</a>

        <script>
            async function upload() {
                const file = document.getElementById('fileInput').files[0];
                if (!file) return alert('Oru image select pannunga!');
                document.getElementById('status').innerText = 'Processing...';

                const formData = new FormData();
                formData.append('file', file);

                const res = await fetch('/remove-bg', { method: 'POST', body: formData });
                if (!res.ok) {
                    document.getElementById('status').innerText = 'Error aagiduchu!';
                    return;
                }
                const blob = await res.blob();
                const url = URL.createObjectURL(blob);
                document.getElementById('result').src = url;
                document.getElementById('result').style.display = 'block';
                document.getElementById('download').href = url;
                document.getElementById('download').style.display = 'inline-block';
                document.getElementById('status').innerText = 'Done!';
            }
        </script>
    </body>
    </html>
    """


@app.get("/health")
def health_check():
    return {"status": "ok", "model": "u2netp-onnx"}


@app.post("/remove-bg")
async def remove_background(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Valid image file upload pannunga.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        if max(image.size) > MAX_IMAGE_DIM:
            image.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)

        orig_size = image.size
        input_tensor = preprocess(image)

        outputs = session.run(None, {input_name: input_tensor})
        mask = postprocess(outputs[0], orig_size)

        result = image.convert("RGBA")
        result.putalpha(mask)

        buf = io.BytesIO()
        result.save(buf, format="PNG", optimize=True, dpi=(300, 300))
        output_bytes = buf.getvalue()

        return Response(content=output_bytes, media_type="image/png")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    finally:
        gc.collect()
