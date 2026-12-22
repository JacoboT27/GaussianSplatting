# RTX 50-series (Blackwell) GPUs need CUDA 12.8 or newer. Current PyTorch wheels use CUDA 13.2,
# and the image's CUDA compiler should match them for the optional gsplat backend (milestone 6).
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /workspace
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cu132 \
    && pip install -r requirements.txt

COPY . .
RUN pip install -e . --no-deps

CMD ["python", "main.py", "--help"]
