# backend/Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.ai/install.sh | sh

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY api.py .
COPY inventory.xlsx .

# Download model (this will run during build)
RUN ollama serve & sleep 5 && ollama pull llama3.2:1b && pkill ollama

EXPOSE 8000

# Start Ollama and API
CMD ollama serve & sleep 5 && uvicorn api:app --host 0.0.0.0 --port 8000