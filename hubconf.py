"""PyTorch Hub entry point, so BrainCT-CLIP can be loaded without cloning.

    import torch

    model = torch.hub.load("seungjunlee96/BrainCT-CLIP", "brainct_clip")
    # Or with local weights (SafeTensors dir, .safetensors, or .ckpt):
    model = torch.hub.load(
        "seungjunlee96/BrainCT-CLIP",
        "brainct_clip",
        weights="/path/to/brainct_clip_stage2.ckpt",
    )

Weights are hosted on the Hugging Face Hub (``seungjunlee96/BrainCT-CLIP``)
rather than inside the git repository.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from brainct_clip import DEFAULT_REPO_ID, BrainCTCLIP

if TYPE_CHECKING:
    import torch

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
    weights: str | os.PathLike[str] | None = None,
    *,
    revision: str | None = None,
    map_location: str | torch.device = "cpu",
) -> BrainCTCLIP:
    """Load the released BrainCT-CLIP model in eval mode.

    Uses ``weights`` if given (a local path or Hugging Face repo ID), otherwise
    ``$BRAINCT_CHECKPOINT`` if set, otherwise downloads from Hugging Face Hub
    (``seungjunlee96/BrainCT-CLIP``).
    """
    if isinstance(weights, os.PathLike):
        resolved: str | Path = Path(weights)
    else:
        resolved = weights or os.environ.get("BRAINCT_CHECKPOINT") or DEFAULT_REPO_ID
    return BrainCTCLIP.from_pretrained(resolved, revision=revision, map_location=map_location)
