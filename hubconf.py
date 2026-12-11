"""PyTorch Hub entry point, so BrainCT-CLIP can be loaded without cloning.

    import torch

    model = torch.hub.load("seungjunlee96/BrainCT-CLIP", "brainct_clip")
    # Or with local weights:
    model = torch.hub.load(
        "seungjunlee96/BrainCT-CLIP",
        "brainct_clip",
        source="/path/to/brainct_clip_stage2.ckpt",
    )

Weights are hosted on the Hugging Face Hub (``seungjunlee96/BrainCT-CLIP``)
rather than inside the git repository.
"""

from __future__ import annotations

import os
from pathlib import Path

from brainct_clip import DEFAULT_REPO_ID, BrainCTCLIP

dependencies = [
    "torch",
    "torchvision",
    "open_clip",
    "timm",
    "transformers",
    "huggingface_hub",
    "safetensors",
]


def brainct_clip(
    source: str | os.PathLike[str] | None = None,
    *,
    revision: str | None = None,
    map_location: str = "cpu",
) -> BrainCTCLIP:
    """Load the released BrainCT-CLIP model in eval mode.

    Uses ``source`` if given, otherwise ``$BRAINCT_CHECKPOINT`` if set,
    otherwise downloads from Hugging Face Hub (``seungjunlee96/BrainCT-CLIP``).
    """
    resolved: str | Path = (
        Path(source)
        if source is not None
        else (os.environ.get("BRAINCT_CHECKPOINT") or DEFAULT_REPO_ID)
    )
    return BrainCTCLIP.from_pretrained(resolved, revision=revision, map_location=map_location)
