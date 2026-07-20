FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip python3.11-venv ffmpeg git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/HHOI_Code
COPY requirements.txt ./
RUN python3.11 -m pip install --no-cache-dir --upgrade pip \
    && python3.11 -m pip install --no-cache-dir -r requirements.txt

COPY hhoi_track5 ./hhoi_track5
COPY scripts ./scripts
COPY README_REPRODUCIBILITY.md ./

ENV PYTHONUNBUFFERED=1
CMD ["bash"]
