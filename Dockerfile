# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    NLTK_DATA=/usr/local/share/nltk_data

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates ffmpeg fonts-dejavu-core fonts-noto-core \
    git libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-build.txt requirements-minigpt4-constraints.txt requirements-jupyter.txt ./
COPY image_attacks/s-attack/requirements.txt /tmp/s-attack-requirements.txt
RUN python -m pip install --no-cache-dir -r requirements-build.txt \
    && python -m pip install --no-cache-dir \
       --index-url "${TORCH_INDEX_URL}" torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    && python -m pip install --no-cache-dir --no-build-isolation -r requirements.txt \
       -c requirements-minigpt4-constraints.txt -r requirements-jupyter.txt -r /tmp/s-attack-requirements.txt \
       'https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.7.1/en_core_web_md-3.7.1-py3-none-any.whl' \
    && python -m nltk.downloader -d "${NLTK_DATA}" averaged_perceptron_tagger \
    && python -m pip check

COPY . .
RUN mkdir -p /app/data /app/checkpoints /app/test_cases /app/completions /app/results \
    && chown 1000:1000 /app/test_cases /app/completions /app/results

USER 1000:1000
EXPOSE 8888
CMD ["python", "-m", "notebook", "--ServerApp.ip=0.0.0.0", "--ServerApp.port=8888", "--ServerApp.port_retries=0", "--ServerApp.open_browser=False", "--ServerApp.allow_root=True", "--ServerApp.root_dir=/app"]
