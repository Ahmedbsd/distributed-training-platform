# CPU-only training worker for Kubeflow Trainer TrainJobs.
# Build from the project root:
#   docker build -f docker/trainer.Dockerfile -t dtp-trainer:0.1.0 .

FROM python:3.11-slim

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

COPY docker/requirements-trainer.txt /tmp/requirements-trainer.txt
RUN pip install -r /tmp/requirements-trainer.txt

# Bake the ImageNet weights into the image so pods never download them.
RUN python -c "from torchvision.models import ResNet50_Weights; \
ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)" \
    && chmod -R a+rX /opt/torch

RUN useradd --create-home --uid 1000 trainer
WORKDIR /app
COPY --chown=trainer:trainer src ./src
COPY --chown=trainer:trainer scripts/minio_sync.py ./scripts/minio_sync.py
COPY --chown=trainer:trainer configs ./configs
COPY --chown=trainer:trainer params.yaml dvc.lock ./
RUN mkdir -p data checkpoints reports mlruns && chown -R trainer:trainer /app

USER trainer
CMD ["python", "-m", "src.training.train", "--help"]
