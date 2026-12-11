"""PyTorch Hub entry point must not collide with ``torch.hub.load`` arguments."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import hubconf

ROOT = Path(__file__).resolve().parents[1]


def test_torch_hub_local_forwards_weights_without_source_collision(tmp_path: Path):
    missing = tmp_path / "missing.ckpt"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        torch.hub.load(str(ROOT), "brainct_clip", source="local", weights=missing)


def test_hubconf_declares_core_dependencies():
    assert {"torch", "open_clip", "transformers", "huggingface_hub", "safetensors"} <= set(
        hubconf.dependencies
    )
