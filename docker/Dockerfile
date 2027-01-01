# NVIDIA CUDA base image for XTTSv2 API Server
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

LABEL description="Docker image for xtts-api-server"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COQUI_TOS_AGREED=1 \
    HOST=0.0.0.0 \
    PORT=8020 \
    DEVICE=cuda \
    SPEAKER_DIR=/xtts-server/speakers \
    OUTPUT_DIR=/xtts-server/output \
    MODEL_DIR=/xtts-server/models \
    TUNNEL_URL=http://localhost:8020

RUN apt-get update && \
    apt-get install --no-install-recommends -y \
    python3 python3-dev python3-pip python3-venv \
    git make g++ ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Install CUDA PyTorch first so coqui-tts reuses it
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install from local source tree
COPY pyproject.toml README.md /app/
COPY xtts_api_server /app/xtts_api_server
RUN pip install --no-cache-dir .

RUN mkdir -p /xtts-server/speakers /xtts-server/output /xtts-server/models

EXPOSE 8020

CMD ["bash", "-c", "python3 -m xtts_api_server --listen -p ${PORT} -d ${DEVICE} -t \"${TUNNEL_URL}\" -sf \"${SPEAKER_DIR}\" -o \"${OUTPUT_DIR}\" -mf \"${MODEL_DIR}\""]
