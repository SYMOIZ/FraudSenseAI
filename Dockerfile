FROM python:3.11-slim

RUN useradd -m -u 1000 appuser

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libgl1-mesa-glx libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p outputs/plots data && chown -R appuser:appuser /app

USER appuser

ENV PYTHONUNBUFFERED=1 \
    DATA_MODE=synthetic \
    EPOCHS=20 \
    RANDOM_SEED=42 \
    TF_CPP_MIN_LOG_LEVEL=2

EXPOSE 8000 8501
