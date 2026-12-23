FROM python:3.13-slim AS builder

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-api.txt .
RUN pip install --no-cache-dir pip==26.3.1 -r requirements-api.txt

FROM python:3.13-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME="/home/appuser" \
    MODEL_BACKEND="gradient_boosting" \
    DVC_PULL_ON_START="false"

RUN pip install --no-cache-dir pip==26.3.1 \
    && rm -rf /usr/local/lib/python3.13/ensurepip \
    && groupadd --gid 10001 appuser && useradd --uid 10001 --gid appuser --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser models/pd_model.joblib models/pd_model_gradient_boosting.joblib ./models/
COPY --chown=appuser:appuser \
    models/production/neural_network/mlp_fp32.onnx \
    models/production/neural_network/preprocessor.joblib \
    models/production/neural_network/feature_names.json \
    models/production/neural_network/training_metadata.json \
    ./models/production/neural_network/

COPY --chown=appuser:appuser dvc.yaml dvc.lock ./
COPY --chown=appuser:appuser .dvc/config ./.dvc/config
COPY --chown=appuser:appuser docker/entrypoint.sh ./docker/entrypoint.sh

RUN sed -i 's/\r$//' ./docker/entrypoint.sh && chmod +x ./docker/entrypoint.sh \
    && mkdir -p /app/data/raw /app/data/processed /app/reports/figures /app/reports/monitoring /app/.dvc/cache /app/.dvc/tmp \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

ENTRYPOINT ["./docker/entrypoint.sh"]
