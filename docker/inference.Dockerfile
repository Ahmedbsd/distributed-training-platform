# CPU inference image: the KServe predictor (default) or the standalone FastAPI server.
# Build from the project root:
#   docker build -f docker/inference.Dockerfile -t dtp-inference:0.1.0 .
# The model is not baked in: KServe's storage initializer copies the serving bundle to /mnt/models.
# Standalone: docker run -p 8080:8080 -v <bundle dir>:/mnt/models -e SERVING_BUNDLE_DIR=/mnt/models \
#   --entrypoint uvicorn dtp-inference:0.1.0 src.deployment.api:app --host 0.0.0.0 --port 8080

FROM python:3.11-slim

# Same environment and torch layer as docker/trainer.Dockerfile, so both images share these layers
# on disk and inside minikube.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    TORCH_HOME=/opt/torch \
    USE_LIBUV=0 \
    GIT_PYTHON_REFRESH=quiet

RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2

COPY docker/requirements-inference.txt /tmp/requirements-inference.txt
RUN pip install -r /tmp/requirements-inference.txt

RUN useradd --create-home --uid 1000 serve
WORKDIR /app
COPY --chown=serve:serve src/__init__.py src/config.py ./src/
COPY --chown=serve:serve src/deployment ./src/deployment
COPY --chown=serve:serve configs/serving.yaml ./configs/serving.yaml

USER serve
EXPOSE 8080
# The ServingRuntime passes only arguments (--model_name, --model_dir, --http_port).
ENTRYPOINT ["python", "-m", "src.deployment.kserve_model"]
CMD ["--model_name=food101-classifier", "--model_dir=/mnt/models"]
