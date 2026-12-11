# Reproducible inference and preprocessing environment for BrainCT-CLIP v1.0.0.
#
# Ubuntu 22.04 / Python 3.10 / PyTorch 2.6.0+cu118, pinned by digest and lock file.
#
# Build from the repository root:
#   docker build -f environments/Dockerfile -t brainct-clip .
#
# Run with GPU and mounted local data/cache:
#   docker run --gpus all -it --rm \
#       -v /path/to/dicoms:/data:ro \
#       -v /path/to/outputs:/outputs \
#       brainct-clip

FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04@sha256:8f9dd0d09d3ad3900357a1cf7f887888b5b74056636cd6ef03c160c3cd4b1d95

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip \
        ca-certificates build-essential git \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && python -m pip install --upgrade pip setuptools wheel \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/brainct-clip

COPY environments/requirements-lock.txt pyproject.toml README.md LICENSE NOTICE ./
RUN python -m pip install -r requirements-lock.txt \
        --extra-index-url https://download.pytorch.org/whl/cu118

COPY . .
RUN python -m pip install --no-deps -e .

RUN python -c "import torch, brainct_clip; \
assert torch.__version__.startswith('2.6.0'), torch.__version__; \
assert torch.version.cuda == '11.8', torch.version.cuda; \
print('brainct_clip ready; torch', torch.__version__, 'cuda', torch.version.cuda)" \
    && python -m pip check \
    && command -v dcm2niix

CMD ["/bin/bash"]
