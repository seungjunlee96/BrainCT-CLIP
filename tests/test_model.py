"""Behavioral tests for BrainCT-CLIP's model components and volume helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

import brainct_clip
from brainct_clip.aggregator import TransformerEncoder
from brainct_clip.model import BrainCTCLIP, _extract_aggregator_config, _looks_like_local_path
from brainct_clip.windowing import WindowOptimizer, conv_to_window, window_to_conv


@pytest.mark.parametrize(
    "level,width", [(30.0, 50.0), (40.0, 80.0), (120.0, 200.0), (44.83, 115.22)]
)
def test_window_conv_round_trip(level: float, width: float):
    weight, bias = window_to_conv(level, width, upbound=1.0)
    recovered_level, recovered_width = conv_to_window(weight, bias, upbound=1.0)
    assert recovered_level == pytest.approx(level, abs=1e-5)
    assert recovered_width == pytest.approx(width, abs=1e-5)


def test_window_optimizer_outputs_bounded_three_channel_tensor():
    module = WindowOptimizer()
    hu = torch.linspace(-1000.0, 3000.0, 16).reshape(1, 1, 4, 4)

    out = module(hu)

    assert out.shape == (1, 3, 4, 4)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_window_optimizer_rejects_invalid_settings():
    with pytest.raises(ValueError, match="sigmoid"):
        WindowOptimizer(act_window="relu")
    with pytest.raises(ValueError, match="window settings"):
        WindowOptimizer(out_channels=3, window_settings=((30, 50),))
    with pytest.raises(ValueError, match="positive"):
        window_to_conv(40.0, 0.0)


def test_transformer_encoder_shapes_and_padding_mask_invariance():
    torch.manual_seed(0)
    encoder = TransformerEncoder(
        max_len=16, num_layers=2, d_model=32, num_heads=4, dim_feedforward=64
    ).eval()
    tokens_a = torch.randn(2, 6, 32)
    tokens_b = tokens_a.clone()
    tokens_b[:, 4:, :] = 999.0  # padded tail corrupted
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)

    hidden_a, cls_a = encoder(tokens_a, attn_mask=mask)
    _, cls_b = encoder(tokens_b, attn_mask=mask)

    assert hidden_a.shape == (2, 7, 32)
    assert cls_a.shape == (2, 32)
    assert torch.allclose(cls_a, cls_b, atol=1e-5)


def test_prepare_volume_clamps_flips_and_pads():
    volume = torch.tensor([-2000.0, 50.0, 5000.0]).reshape(3, 1, 1)

    prepared = brainct_clip.prepare_volume(volume, n_slices=5)

    assert prepared.shape == (1, 5, 1, 1)
    assert prepared[0, :, 0, 0].tolist() == [3072.0, 50.0, -1000.0, 0.0, 0.0]


def test_prepare_volume_rejects_non_3d_tensor():
    with pytest.raises(ValueError, match="3D tensor"):
        brainct_clip.prepare_volume(torch.zeros(1, 4, 8, 8))
    with pytest.raises(ValueError, match="positive"):
        brainct_clip.prepare_volume(torch.zeros(4, 8, 8), n_slices=0)


def test_zero_shot_rejects_unresized_volume():
    dummy_model = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError, match="224, 224"):
        brainct_clip.zero_shot(dummy_model, torch.zeros(32, 512, 512), age=65, sex="male")


def test_load_volume_reads_saved_tensor_and_validates(tmp_path: Path):
    good = tmp_path / "data.pt"
    torch.save({"volume": torch.ones(4, 8, 8, dtype=torch.int16)}, good)

    loaded = brainct_clip.load_volume(good)

    assert loaded.dtype == torch.float32
    assert loaded.shape == (4, 8, 8)

    bad = tmp_path / "bad.pt"
    torch.save({"wrong_key": torch.ones(4, 8, 8)}, bad)
    with pytest.raises(ValueError, match="'volume'"):
        brainct_clip.load_volume(bad)

    with pytest.raises(FileNotFoundError):
        brainct_clip.load_volume(tmp_path / "missing.pt")


def test_from_pretrained_rejects_missing_local_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        BrainCTCLIP.from_pretrained(tmp_path / "missing.ckpt")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        BrainCTCLIP.from_pretrained("local_missing_weights.safetensors")


@pytest.mark.parametrize(
    "source,expected",
    [
        ("seungjunlee96/BrainCT-CLIP", False),
        ("MI2RL-AMC/BrainCT-CLIP", False),
        ("./weights", True),
        ("/tmp/model.safetensors", True),
        ("brainct_clip_stage2.ckpt", True),
        ("just_a_folder", True),
    ],
)
def test_source_path_vs_hub_id_detection(source: str, expected: bool):
    assert _looks_like_local_path(source) is expected


def test_aggregator_config_filters_unknown_checkpoint_keys():
    filtered = _extract_aggregator_config(
        {"name": "transformer_encoder", "pos_encoding_name": "sinusoidal", "num_layers": 4}
    )
    assert filtered["num_layers"] == 4
    assert "name" not in filtered
    assert "pos_encoding_name" not in filtered


@pytest.mark.requires_weights
def test_released_checkpoint_and_safetensors_agree():
    ckpt = os.environ.get("BRAINCT_CHECKPOINT")
    st_dir = os.environ.get("BRAINCT_SAFETENSORS_DIR")
    if not ckpt or not Path(ckpt).is_file():
        pytest.skip("set BRAINCT_CHECKPOINT to run released-weight verification")

    model_ckpt = BrainCTCLIP.from_pretrained(ckpt, map_location="cpu")
    windows = brainct_clip.learned_windows(model_ckpt)
    assert [(round(level, 1), round(width)) for level, width in windows] == [
        (29.8, 71),
        (44.8, 115),
        (121.0, 293),
    ]

    if st_dir and Path(st_dir).is_dir():
        model_st = BrainCTCLIP.from_pretrained(st_dir, map_location="cpu")
        torch.manual_seed(0)
        vol = torch.randn(32, 224, 224) * 50 + 40
        assert brainct_clip.zero_shot(model_ckpt, vol, age=65, sex="male") == (
            brainct_clip.zero_shot(model_st, vol, age=65, sex="male")
        )
