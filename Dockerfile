# Web app image: FastAPI backend + static frontend, serving precomputed scores.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 ARROW_DEFAULT_MEMORY_POOL=system
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY api/ api/
COPY web/ web/
COPY src/eviction_risk/__init__.py src/eviction_risk/reasons.py src/eviction_risk/
COPY models/meta.json models/final_results.json models/analysis.json models/xgb.json models/
COPY data/processed/scores_app.parquet data/processed/features_app.parquet data/processed/
# Hosts like Render and Hugging Face pass the port in $PORT.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
