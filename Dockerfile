FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3 python3-pip && rm -rf /var/lib/apt/lists/*
RUN ln -s /usr/bin/python3 /usr/bin/python

# Caches & defaults (note: no TRANSFORMERS_CACHE to avoid deprecation warning)
ENV HF_HOME=/app/.cache/hf \
    TOKENIZERS_PARALLELISM=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    GPU_SELECT_POLICY=max_free \
    AMP_DTYPE=bf16 \
    ATTN_IMPL=sdpa

WORKDIR /app
COPY requirements.txt /app/requirements.txt

# 1) Install the CUDA 12.8-enabled PyTorch wheel (Blackwell support)
#    You can pin to a specific version (e.g., 2.7.0) or leave unpinned to get latest cu128.
RUN pip3 install --no-cache-dir -U pip && \
    pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0

# Optional verifications (one-liners, avoid heredocs)
RUN python -c "import torch, sys; print('>>> torch', torch.__version__, 'cuda?', torch.cuda.is_available(), 'cc=', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None, file=sys.stderr)"

# 2) Install the rest (NOTE: requirements.txt MUST NOT contain 'torch')
RUN pip3 install --no-cache-dir -r /app/requirements.txt
RUN python -c "import transformers, sys; print('>>> transformers', transformers.__version__, file=sys.stderr)"

COPY . /app

# Helpful defaults (override in compose/env)
ENV TRANSLATION_QUEUE=translation_tasks \
    TRANSLATION_PREFETCH=1

CMD ["python", "-u", "worker.py"]
