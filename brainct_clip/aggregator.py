"""Inter-slice Transformer: aggregates per-slice embeddings into one examination
embedding through a ``[CLS]`` token."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_len: int) -> None:
        super().__init__()
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float() * -(math.log(10000.0) / embedding_dim)
        )
        encoding = torch.zeros(max_len, embedding_dim)
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        # Kept as a plain attribute rather than a registered buffer because the
        # released checkpoints do not contain this key in their state_dict.
        self.positional_encoding = encoding.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.positional_encoding[:, : x.size(1)].to(x.device)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        max_len: int = 50,
        num_layers: int = 6,
        d_model: int = 512,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=not norm_first
        )

    def forward(
        self, src: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate slice embeddings into an examination embedding.

        Parameters
        ----------
        src:
            Per-slice embeddings of shape ``(batch, n_slices, d_model)``.
        attn_mask:
            Optional boolean/binary mask of shape ``(batch, n_slices)`` with
            ``True``/``1`` for real slices and ``False``/``0`` for padding.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(hidden_states, cls_embedding)``.
        """
        src = self.pos_encoding(src)
        src = torch.cat([self.cls_token.expand(src.size(0), -1, -1), src], dim=1)
        padding_mask = None
        if attn_mask is not None:
            cls = torch.ones(attn_mask.size(0), 1, dtype=torch.bool, device=attn_mask.device)
            padding_mask = ~torch.cat([cls, attn_mask.bool()], dim=1)
        hidden = self.transformer_encoder(src, src_key_padding_mask=padding_mask)
        return hidden, hidden[:, 0]
