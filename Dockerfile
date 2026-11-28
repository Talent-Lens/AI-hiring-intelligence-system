FROM node:22-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app

# Persist baked HF model weights inside the container for instant offline cold starts
ENV HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

# Install Linux system dependencies required by OpenCV and audio/video processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application files & built React bundle
COPY . .
COPY --from=frontend-builder /static/app ./static/app

# Expose port 7860 (Hugging Face Spaces default port)
EXPOSE 7860

# Run uvicorn server with correct case matching Backend folder
CMD ["uvicorn", "Backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
