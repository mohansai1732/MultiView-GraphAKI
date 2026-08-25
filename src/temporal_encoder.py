"""
GraphAKI Temporal and Static Lab Encoder Modules.

Provides:
  1. TemporalLabEncoder: Transformer-based longitudinal laboratory sequence encoder
     for variable-length pre-t0 time-series measurements with continuous time encoding
     and attention padding masks.
  2. StaticLabEncoder / FallbackLabEncoder: MLP-based encoder for engineered pre-t0
     lab feature summaries when reliable timestamps are unavailable.

Documented fallback:
  "Temporal modeling unavailable because reliable timestamps were not present."
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class ContinuousTimeEncoding(nn.Module):
    """Continuous sinusoidal time encoding for non-uniformly spaced clinical timestamps.

    Args:
        d_model: Dimensionality of the time embedding.
        max_time: Maximum expected time horizon (default: 1000.0 days).
    """

    def __init__(self, d_model: int, max_time: float = 1000.0) -> None:
        super().__init__()
        self.d_model = d_model
        # Frequency terms: omega_k = 1 / (max_time ** (2k / d_model))
        half_dim = d_model // 2
        freqs = torch.exp(
            torch.arange(0, half_dim, dtype=torch.float32) * -(math.log(max_time) / max(1, half_dim - 1))
        )
        self.register_buffer("freqs", freqs)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """Encode timestamps into continuous time embeddings.

        Args:
            timestamps: Tensor of shape [batch_size, seq_len] representing relative days or hours.

        Returns:
            Tensor of shape [batch_size, seq_len, d_model].
        """
        # timestamps: [B, L, 1]
        t = timestamps.unsqueeze(-1)
        angles = t * self.freqs  # [B, L, half_dim]
        sin_part = torch.sin(angles)
        cos_part = torch.cos(angles)
        time_emb = torch.cat([sin_part, cos_part], dim=-1)

        # Handle odd d_model if necessary
        if time_emb.shape[-1] < self.d_model:
            time_emb = nn.functional.pad(time_emb, (0, self.d_model - time_emb.shape[-1]))
        return time_emb


class TemporalLabEncoder(nn.Module):
    """Transformer Encoder for longitudinal laboratory sequences (pre-t0 only).

    Pipeline:
      Lab sequence [B, L, num_lab_features]
        ↓
      Feature Projection (Linear -> LayerNorm -> GELU -> Dropout)
        ↓
      Continuous Time Encoding addition (from timestamps [B, L])
        ↓
      Transformer Encoder (with src_key_padding_mask for variable lengths)
        ↓
      Masked Average / Attention Pooling
        ↓
      Patient-level Lab Embedding Z_lab [B, embedding_dim]

    Args:
        lab_dim: Number of lab feature variables per time-step (default: 10).
        hidden_dim: Transformer hidden dimension (default: 128).
        embedding_dim: Output embedding dimension Z_lab (default: 128).
        heads: Number of attention heads (default: 4).
        layers: Number of Transformer encoder layers (default: 2).
        dropout: Dropout rate (default: 0.2).
    """

    def __init__(
        self,
        lab_dim: int = 10,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lab_dim = lab_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.heads = heads
        self.layers = layers
        self.dropout_rate = dropout

        # 1. Feature projection
        self.feature_projection = nn.Sequential(
            nn.Linear(lab_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 2. Continuous time encoding
        self.time_encoding = ContinuousTimeEncoding(d_model=hidden_dim)

        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
            enable_nested_tensor=False,
        )

        # 4. Output projection
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        timestamps: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for temporal lab sequence.

        Args:
            x: Tensor of shape [batch_size, seq_len, lab_dim] (pre-t0 measurements).
            timestamps: Tensor of shape [batch_size, seq_len] (pre-t0 relative times).
            padding_mask: BoolTensor of shape [batch_size, seq_len], where True indicates
                          padded/missing time-steps to be ignored in self-attention.

        Returns:
            Z_lab: Patient-level lab embedding of shape [batch_size, embedding_dim].
        """
        batch_size, seq_len, _ = x.shape

        # 1. Project features and add time encoding
        proj = self.feature_projection(x)  # [B, L, hidden_dim]
        time_emb = self.time_encoding(timestamps)  # [B, L, hidden_dim]
        h = proj + time_emb

        # 2. Transformer encoding with padding mask
        # src_key_padding_mask: [B, L] (True = ignore)
        encoded = self.transformer_encoder(h, src_key_padding_mask=padding_mask)  # [B, L, hidden_dim]

        # 3. Masked average pooling across valid time steps
        if padding_mask is not None:
            # valid_mask: [B, L, 1], True for valid tokens
            valid_mask = (~padding_mask).unsqueeze(-1).float()
            sum_encoded = torch.sum(encoded * valid_mask, dim=1)  # [B, hidden_dim]
            valid_counts = torch.clamp(torch.sum(valid_mask, dim=1), min=1.0)  # [B, 1]
            pooled = sum_encoded / valid_counts
        else:
            pooled = torch.mean(encoded, dim=1)  # [B, hidden_dim]

        # 4. Output embedding
        return self.output_layer(pooled)  # [B, embedding_dim]


class StaticLabEncoder(nn.Module):
    """Fallback encoder for pre-t0 engineered lab summary statistics.

    Used when timestamped longitudinal sequences are unavailable.

    Note:
      "Temporal modeling unavailable because reliable timestamps were not present."

    Architecture:
      Input (engineered_lab_summary)
        ↓
      Linear(input_dim -> hidden_dim)
        ↓
      LayerNorm(hidden_dim)
        ↓
      GELU()
        ↓
      Dropout(dropout)
        ↓
      Linear(hidden_dim -> embedding_dim)
        ↓
      Lab Embedding (Z_lab)
    """

    def __init__(
        self,
        input_dim: int = 110,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.dropout_rate = dropout
        self.doc_notice = "Temporal modeling unavailable because reliable timestamps were not present."

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for static lab summaries.

        Args:
            x: Tensor of shape [batch_size, input_dim].

        Returns:
            Z_lab: Dense lab embedding of shape [batch_size, embedding_dim].
        """
        if x.dim() != 2:
            raise ValueError(f"Expected 2D input [batch_size, input_dim], got shape {x.shape}")
        return self.network(x)


# Alias for explicit fallback identification
FallbackLabEncoder = StaticLabEncoder


if __name__ == "__main__":
    # Smoke test for TemporalLabEncoder
    temporal_enc = TemporalLabEncoder(lab_dim=10, hidden_dim=128, embedding_dim=128, heads=4, layers=2)
    dummy_seq = torch.randn(8, 20, 10)
    dummy_times = torch.linspace(0, 10, 20).repeat(8, 1)
    dummy_mask = torch.zeros(8, 20, dtype=torch.bool)
    dummy_mask[:, 15:] = True  # Last 5 steps padded
    z_temp = temporal_enc(dummy_seq, dummy_times, dummy_mask)
    print(f"TemporalLabEncoder output shape: {z_temp.shape} (Expected: [8, 128])")

    # Smoke test for StaticLabEncoder fallback
    static_enc = StaticLabEncoder(input_dim=110, hidden_dim=128, embedding_dim=128)
    dummy_static = torch.randn(8, 110)
    z_static = static_enc(dummy_static)
    print(f"StaticLabEncoder output shape: {z_static.shape} (Expected: [8, 128])")
