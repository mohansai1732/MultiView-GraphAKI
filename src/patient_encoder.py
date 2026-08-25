"""
GraphAKI Clinical Encoder Module.

Encodes static/tabular clinical patient features (demographics, vitals, baseline labs,
comorbidities, surgery categories) into a dense clinical embedding Z_clinical.

Architecture:
  Input (clinical_features)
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
  Clinical Embedding (Z_clinical)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClinicalEncoder(nn.Module):
    """Clinical feature encoder producing dense patient representation Z_clinical.

    Args:
        input_dim: Number of input clinical features (e.g., 45 from preprocessor).
        hidden_dim: Dimension of the intermediate hidden layer (default: 128).
        embedding_dim: Output dimension of Z_clinical (default: 128).
        dropout: Dropout probability (default: 0.2).
    """

    def __init__(
        self,
        input_dim: int = 45,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.dropout_rate = dropout

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of clinical encoder.

        Args:
            x: Tensor of shape [batch_size, input_dim] or [num_patients, input_dim].

        Returns:
            Z_clinical: Dense clinical embeddings of shape [batch_size, embedding_dim].
        """
        if x.dim() != 2:
            raise ValueError(f"Expected 2D input [batch_size, input_dim], got shape {x.shape}")
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Input feature dimension mismatch: expected {self.input_dim}, got {x.shape[1]}"
            )
        return self.network(x)


if __name__ == "__main__":
    # Quick sanity check
    encoder = ClinicalEncoder(input_dim=45, hidden_dim=128, embedding_dim=128)
    dummy_x = torch.randn(16, 45)
    out = encoder(dummy_x)
    print(f"ClinicalEncoder output shape: {out.shape} (Expected: [16, 128])")
