FROM python:3.13-slim

# System dependencies for scientific Python and Pillow image handling
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo \
    zlib1g \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pre-copy only dependency manifests when available to leverage Docker cache
COPY pyproject.toml uv.lock* /app/

RUN pip install --no-cache-dir --upgrade pip

# Install project dependencies as defined in pyproject.toml
# This ensures versions are sourced from your project configuration
RUN pip install --no-cache-dir .

# Copy the full project
COPY . /app

# Default is no CMD because MLflow supplies the command from MLproject

