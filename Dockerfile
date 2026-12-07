# syntax=docker/dockerfile:1

FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-dev gcc g++ ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY builder/requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:$PATH"
# CTranslate2/OMP бачать усі ядра хоста, а не квоту контейнера. Pod-тест 2026-12-08 (K=4):
# 2 потоки — CPU Whisper −17%, пропускна здатність та сама (обмежує GPU).
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 ca-certificates ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

ARG WHISPER_MODELS=large-v2
ENV WHISPER_MODELS=${WHISPER_MODELS}
COPY builder/fetch_models.py /fetch_models.py
RUN python /fetch_models.py && rm /fetch_models.py

COPY src/rp_schema.py /rp_schema.py
COPY src/predict.py /predict.py
COPY src/rp_handler.py /rp_handler.py

CMD ["python", "-u", "/rp_handler.py"]
