# Dockerfile for Custom LLM Assistant - Training & Inference
# This image supports both training and serving models

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3-dev \
    git \
    curl \
    wget \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Install additional RAG dependencies
RUN pip3 install --no-cache-dir \
    pypdf \
    unstructured \
    nltk \
    pillow \
    lxml

# Copy application files
COPY . .

# Create necessary directories
RUN mkdir -p /app/models /app/data /app/vectorstore /app/docs

# Download NLTK data
RUN python3 -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

# Expose ports
# 8000: vLLM API server
# 8501: Streamlit UI
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command (override with docker-compose or run command)
CMD ["python3", "train.py", "--help"]
