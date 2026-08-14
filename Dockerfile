FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY configs/ ./configs/
# The interactive page served at / (falls back to a notice if absent)
COPY docs/ ./docs/

# MLflow tracking URI (override in docker-compose or K8s)
ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV MODEL_URI=models:/fraud-detector/Production

EXPOSE 8000

CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
