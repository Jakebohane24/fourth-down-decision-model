FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NFL_DB_PATH=/app/data/deployment_nfl.sqlite \
    NFL_PREDICTION_DB=/app/data/deployment_predictions.sqlite

WORKDIR /app

COPY requirements-api.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api api
COPY src src
COPY artifacts artifacts
COPY data/deployment_nfl.sqlite data/deployment_nfl.sqlite
COPY data/deployment_predictions.sqlite data/deployment_predictions.sqlite

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
