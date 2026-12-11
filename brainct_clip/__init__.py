"""BrainCT-CLIP: a vision-language foundation model for non-contrast brain CT."""

from __future__ import annotations

from pathlib import Path

import torch

from brainct_clip import prompts
from brainct_clip.model import DEFAULT_REPO_ID, BrainCTCLIP
from brainct_clip.windowing import learned_windows

__all__ = [
    "DEFAULT_REPO_ID",
    "BrainCTCLIP",
    "learned_windows",
    "load_volume",
    "prepare_volume",
    "prompts",
    "zero_shot",
]

HU_MIN, HU_MAX = -1000, 3072
EXPECTED_SLICE_SIZE = (224, 224)


def load_volume(path: str | Path) -> torch.Tensor:
    """Load a preprocessed HU volume written by ``python -m brainct_clip.preprocess``.

    Returns a float32 tensor of shape ``(slices, height, width)``.
    """
    volume_path = Path(path)
    if not volume_path.is_file():
        raise FileNotFoundError(f"preprocessed volume not found: {volume_path}")
    try:
        payload = torch.load(volume_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"{volume_path} is not a tensor file written by brainct_clip.preprocess: {exc}"
        ) from exc

    if isinstance(payload, dict) and "volume" in payload:
        tensor = payload["volume"].float()
    elif isinstance(payload, dict) and "imgs" in payload:
        tensor = payload["imgs"].float()
    else:
        raise ValueError(f"{volume_path}: expected a dict with a 'volume' tensor")

    if tensor.ndim != 3:
        raise ValueError(
            f"{volume_path}: expected a 3D tensor (slices, H, W), got shape {tuple(tensor.shape)}"
        )
    return tensor


def prepare_volume(volume: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    """Convert a ``(slices, H, W)`` HU volume into a ``(1, n_slices, H, W)`` model input.

    Clamps to ``[-1000, 3072]`` HU, orders slices cranial-to-caudal (top of head
    first), and keeps the first ``n_slices`` slices or zero-pads up to them.
    """
    if volume.ndim != 3:
        raise ValueError(
            f"prepare_volume expects a 3D tensor (slices, H, W), got shape {tuple(volume.shape)}"
        )
    if n_slices <= 0:
        raise ValueError(f"n_slices must be positive, got {n_slices}")
    x = torch.clamp(volume.float(), HU_MIN, HU_MAX).flip(0)[:n_slices]
    pad = x.new_zeros(n_slices - x.shape[0], *x.shape[1:])
    return torch.cat([x, pad]).unsqueeze(0)


@torch.no_grad()
def zero_shot(
    model: BrainCTCLIP,
    volume: torch.Tensor,
    age: int | float | str,
    sex: str,
) -> dict[str, float]:
    """Zero-shot class probabilities for one non-contrast brain CT examination.

    Parameters
    ----------
    model:
        A loaded :class:`BrainCTCLIP` model (in eval mode).
    volume:
        Preprocessed ``(slices, 224, 224)`` Hounsfield-unit volume.
    age:
        Patient age in years (inserted into the radiology prompt).
    sex:
        Patient sex, e.g. ``"male"`` or ``"female"``.

    Returns
    -------
    dict[str, float]
        Probabilities for ``{"Normal", "Benign", "Critical"}`` summing to 1.0.
        ``"Critical"`` is the remarkable-finding score used in the paper.

    Notes
    -----
    Calls ``model(x, text)`` without ``attn_mask`` (attending over zero-padded
    slices when fewer than 32 slices exist), matching the published zero-shot
    evaluation.
    """
    if volume.ndim != 3 or tuple(volume.shape[1:]) != EXPECTED_SLICE_SIZE:
        raise ValueError(
            f"zero_shot expects a preprocessed (slices, 224, 224) HU volume, got shape "
            f"{tuple(volume.shape)}. Run `python -m brainct_clip.preprocess` first."
        )
    device = next(model.parameters()).device
    x = prepare_volume(volume, model.n_slices).to(device)
    text = model.tokenizer(prompts.build_all(age, sex)).to(device)
    img, txt, scale = model(x, text)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    prob = (scale * img @ txt.t()).softmax(dim=-1).squeeze(0)
    return {
        severity: p for (severity, _), p in zip(prompts.CLASSES, prob.tolist(), strict=True)
    }
