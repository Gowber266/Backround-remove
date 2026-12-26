# PosterCut AI - Cloud GPU Production Dockerfile
# Uses official PyTorch CUDA runtime image so egeorcun/lucida runs on NVIDIA GPUs
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app

# Install system libraries required by Pillow / image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Cache Hugging Face models inside the container workspace
ENV HF_HOME=/app/.cache/huggingface
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
