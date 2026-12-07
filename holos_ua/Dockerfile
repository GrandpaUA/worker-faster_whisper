# syntax=docker/dockerfile:1

# HolosTTS Ukrainian (patriotyk/HolosTTS) — наступник StyleTTS2 від того ж автора.
# Інференс — дзеркало HF space patriotyk/HolosTTS (holos-tts + ipa-uk +
# ukrainian-word-stress), контракт — як у styletts2_ua (див. src/rp_handler.py).

# ---- Stage 1: збірка Python-залежностей (компілятори лишаються тут) ----
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# git — для pip-залежностей з GitHub (ipa-uk, ukrainian-word-stress)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-dev gcc g++ ca-certificates git && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY builder/requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

# ---- Stage 2: чистий runtime ----
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:$PATH"
# torch бачить усі ядра хоста, а не квоту контейнера. Pod-тест 2026-12-08 (K=4):
# 2 потоки — CPU Holos −25%, пропускна здатність та сама (обмежує GPU).
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

# python3 — для venv; libsndfile1 — soundfile/librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 ca-certificates libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

# Handler + verbalizer ДО префетчу: fetch_models.py імпортує їх і ганяє
# саніті-синтез, тож код і моделі перевіряються ще на білді.
COPY src/ /

COPY builder/fetch_models.py /fetch_models.py
RUN python /fetch_models.py && rm /fetch_models.py

# Runtime без мережних завантажень: усі моделі вже в образі (фейли голосно).
ENV HF_HUB_OFFLINE=1

CMD ["python", "-u", "/rp_handler.py"]
