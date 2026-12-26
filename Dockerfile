FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model_quantized.onnx','model.onnx')"
COPY . .
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000}
