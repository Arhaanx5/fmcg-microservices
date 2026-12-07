FROM python:3.11-slim

WORKDIR /app

# Install curl for healthcheck and lame for fast in-memory MP3 audio compression
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    lame \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY main.py .

EXPOSE 8087

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8087/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8087"]
