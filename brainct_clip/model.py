"""BrainCT-CLIP: BiomedCLIP with a learnable CT-windowing module in front of the
image encoder and an inter-slice Transformer after it (Fig. 1a)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision.transforms.v2 as v2
from huggingface_hub import hf_hub_download
from open_clip import create_model_from_pretrained, get_tokenizer
from open_clip.model import CustomTextCLIP
from open_clip.tokenizer import HFTokenizer
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from brainct_clip.aggregator import TransformerEncoder
from brainct_clip.windowing import WindowOptimizer

DEFAULT_REPO_ID = "seungjunlee96/BrainCT-CLIP"
SAFETENSORS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
PUBMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
VISION_MODEL_NAME = "vit_base_patch16_224"
EMBED_DIM = 512
IMAGE_SIZE = 224
CONTEXT_LENGTH = 256
DEFAULT_N_SLICES = 32
OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)

_AGGREGATOR_KEYS = frozenset(
    {
        "max_len",
        "num_layers",
        "d_model",
        "num_heads",
        "dim_feedforward",
        "dropout",
        "norm_first",
    }
)

DEFAULT_AGGREGATOR_CONFIG: dict[str, Any] = {
    "max_len": 50,
    "num_layers": 6,
    "d_model": 512,
    "num_heads": 8,
    "dim_feedforward": 2048,
    "dropout": 0.1,
    "norm_first": True,
}


def _extract_aggregator_config(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Filter a checkpoint or config dict down to ``TransformerEncoder`` parameters."""
    config = dict(DEFAULT_AGGREGATOR_CONFIG)
    if raw is not None:
        config.update({k: raw[k] for k in _AGGREGATOR_KEYS if k in raw})
    return config


def _build_backbone(*, pretrained: bool) -> tuple[nn.Module, Any]:
    """Build the BiomedCLIP ViT-B/16 + PubMedBERT-256 backbone and tokenizer.

    When ``pretrained=False`` (used by :meth:`BrainCTCLIP.from_pretrained`), the
    architecture is constructed directly from BiomedCLIP's config so that
    ~1.2 GB of upstream BiomedCLIP/PubMedBERT weights are not downloaded only
    to be immediately overwritten by BrainCT-CLIP's checkpoint.
    """
    if pretrained:
        model, _ = create_model_from_pretrained(BIOMEDCLIP)
        return model, get_tokenizer(BIOMEDCLIP)

    model = CustomTextCLIP(
        embed_dim=EMBED_DIM,
        vision_cfg={
            "timm_model_name": VISION_MODEL_NAME,
            "timm_model_pretrained": False,
            "timm_pool": "",
            "timm_proj": "linear",
            "image_size": IMAGE_SIZE,
        },
        text_cfg={
            "hf_model_name": PUBMEDBERT,
            "hf_tokenizer_name": PUBMEDBERT,
            "hf_model_pretrained": False,
            "hf_proj_type": "mlp",
            "hf_pooler_type": "cls_last_hidden_state_pooler",
            "context_length": CONTEXT_LENGTH,
        },
    )
    tokenizer = HFTokenizer(PUBMEDBERT, context_length=CONTEXT_LENGTH)
    return model, tokenizer


class BrainCTCLIP(nn.Module):
    """``model(volume, text)`` -> ``(image_features, text_features, logit_scale)``.

    * ``volume``: ``(batch, n_slices, 224, 224)`` in Hounsfield units
      (see :func:`brainct_clip.prepare_volume`);
    * ``text``: prompts tokenized with ``model.tokenizer``.

    Returns one 512-d embedding per examination and per prompt (unnormalized)
    and the learned temperature, already exponentiated.
    """

    def __init__(
        self,
        n_slices: int = DEFAULT_N_SLICES,
        feature_aggregator_config: Mapping[str, Any] | None = None,
        *,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.n_slices = n_slices
        self.feature_aggregator_config = _extract_aggregator_config(feature_aggregator_config)
        self.model, self.tokenizer = _build_backbone(pretrained=pretrained_backbone)

        # One HU channel -> three learned windows, then CLIP normalization.
        self.windowing_layer = nn.Sequential(
            WindowOptimizer(
                in_channels=1, out_channels=3, act_window="sigmoid", upbound_window=1.0
            ),
            v2.Normalize(mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD),
        )
        self.feature_aggregator = TransformerEncoder(**self.feature_aggregator_config)

    def config_dict(self) -> dict[str, Any]:
        """Architecture settings needed to reconstruct this module."""
        return {
            "model_type": "brainct_clip",
            "n_slices": self.n_slices,
            "feature_aggregator_config": dict(self.feature_aggregator_config),
        }

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Write ``model.safetensors`` and ``config.json`` to ``save_directory``."""
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_safetensors(tensors, str(directory / SAFETENSORS_FILENAME))
        (directory / CONFIG_FILENAME).write_text(
            json.dumps(self.config_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return directory

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path = DEFAULT_REPO_ID,
        *,
        revision: str | None = None,
        map_location: str | torch.device = "cpu",
    ) -> BrainCTCLIP:
        """Load BrainCT-CLIP in eval mode from Hugging Face Hub or a local path.

        Parameters
        ----------
        source:
            A Hugging Face Hub repo ID (default ``"seungjunlee96/BrainCT-CLIP"``),
            a local directory containing ``model.safetensors`` and ``config.json``,
            a local ``.safetensors`` file, or a local ``.ckpt`` file.
        revision:
            Optional Git revision (commit SHA, tag, or branch) when loading from
            Hugging Face Hub.
        map_location:
            Target device for loaded tensors (default ``"cpu"``).
        """
        path = Path(source)
        if path.exists():
            return cls._load_local(path, map_location=map_location)

        if _looks_like_local_path(str(source)):
            raise FileNotFoundError(f"checkpoint path does not exist: {path}")

        return cls._load_hub(str(source), revision=revision, map_location=map_location)

    @classmethod
    def _load_local(cls, path: Path, *, map_location: str | torch.device) -> BrainCTCLIP:
        if path.is_dir():
            return cls._load_safetensors(
                path / SAFETENSORS_FILENAME, path / CONFIG_FILENAME, map_location=map_location
            )
        if path.suffix == ".safetensors":
            sibling_config = path.with_name(CONFIG_FILENAME)
            return cls._load_safetensors(
                path,
                sibling_config if sibling_config.exists() else None,
                map_location=map_location,
            )
        return cls._load_ckpt(path, map_location=map_location)

    @classmethod
    def _load_hub(
        cls, repo_id: str, *, revision: str | None, map_location: str | torch.device
    ) -> BrainCTCLIP:
        config_path = Path(
            hf_hub_download(repo_id=repo_id, filename=CONFIG_FILENAME, revision=revision)
        )
        weights_path = Path(
            hf_hub_download(repo_id=repo_id, filename=SAFETENSORS_FILENAME, revision=revision)
        )
        return cls._load_safetensors(weights_path, config_path, map_location=map_location)

    @classmethod
    def _from_config_and_state_dict(
        cls,
        config: Mapping[str, Any],
        state_dict: Mapping[str, torch.Tensor],
        *,
        map_location: str | torch.device,
    ) -> BrainCTCLIP:
        model = cls(
            n_slices=config.get("n_slices", DEFAULT_N_SLICES),
            feature_aggregator_config=config.get("feature_aggregator_config"),
            pretrained_backbone=False,
        )
        model.load_state_dict(state_dict)
        return model.to(map_location).eval()

    @classmethod
    def _load_ckpt(cls, path: Path, *, map_location: str | torch.device) -> BrainCTCLIP:
        # Load onto CPU first to avoid transient double GPU allocation before model.to().
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" not in ckpt or "hyper_parameters" not in ckpt:
            raise ValueError(
                f"{path} is not a BrainCT-CLIP checkpoint (expected 'state_dict' and "
                "'hyper_parameters')"
            )
        return cls._from_config_and_state_dict(
            ckpt["hyper_parameters"], ckpt["state_dict"], map_location=map_location
        )

    @classmethod
    def _load_safetensors(
        cls,
        weights_path: Path,
        config_path: Path | None,
        *,
        map_location: str | torch.device,
    ) -> BrainCTCLIP:
        if not weights_path.is_file():
            raise FileNotFoundError(f"weights file not found: {weights_path}")
        config: dict[str, Any] = {}
        if config_path is not None:
            if not config_path.is_file():
                raise FileNotFoundError(f"model config not found: {config_path}")
            config = json.loads(config_path.read_text(encoding="utf-8"))
        state_dict = load_safetensors(str(weights_path), device="cpu")
        return cls._from_config_and_state_dict(config, state_dict, map_location=map_location)

    def forward(
        self,
        volume: torch.Tensor,
        text: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, n_slices, h, w = volume.shape
        slices = self.windowing_layer(volume.reshape(batch * n_slices, 1, h, w))
        img_features, text_features, logit_scale = self.model(slices, text)
        _, img_features = self.feature_aggregator(
            img_features.view(batch, n_slices, -1), attn_mask=attn_mask
        )
        return img_features, text_features, logit_scale


def _looks_like_local_path(source: str) -> bool:
    """Distinguish a missing local path from a Hugging Face ``owner/repo`` ID."""
    if source.startswith(("/", "./", "../", "~")):
        return True
    if Path(source).suffix in {".ckpt", ".pt", ".pth", ".safetensors", ".bin"}:
        return True
    return source.count("/") != 1
