# syntax=docker/dockerfile:1
# ReLI with the browser interface, open-vocabulary perception, rosbridge and speech.
#
#   docker build -t reli .
#   docker build -t reli:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#
# The default PyTorch wheels support NVIDIA GPUs (run with --gpus all); the CPU index gives a much smaller image.

FROM python:3.12-slim

ARG EXTRAS=web,vision,ros,speech,anthropic,gemini
ARG TORCH_INDEX=

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/reli
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN if [ -n "$TORCH_INDEX" ]; then \
        pip install torch torchvision --index-url "$TORCH_INDEX"; \
    fi \
    && pip install ".[${EXTRAS}]"

WORKDIR /work
EXPOSE 8080
ENTRYPOINT ["reli"]
CMD ["web", "-c", "sim", "--host", "0.0.0.0"]
