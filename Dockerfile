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
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    EMBEDDED_WORKER=true \
    RUN_MIGRATIONS=true

# Install Linux system dependencies required by OpenCV, audio/video processing, and healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch in its own cached layer (avoids re-downloading on requirements edits)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=30 --retries 10 --index-url https://download.pytorch.org/whl/cpu torch

# Install Python dependencies with BuildKit pip cache mount
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=30 --retries 10 -r requirements.txt

# Bake SpaCy and SentenceTransformer weights inside the image for instant offline cold starts
# Disable hf_xet during build so Hugging Face downloads use standard resumable HTTPS
ENV HF_HUB_DISABLE_XET=1
RUN python -m spacy download en_core_web_sm
RUN python -u -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application files & built React bundle
COPY . .
COPY --from=frontend-builder /static/app ./static/app
RUN chmod +x /app/entrypoint.sh

# Expose port 7860 (Hugging Face Spaces default port)
EXPOSE 7860

# Launch migrations (if DATABASE_URL configured) + API (+ embedded ARQ worker when EMBEDDED_WORKER=true)
CMD ["/app/entrypoint.sh"]
