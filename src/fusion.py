"""
GraphAKI Multimodal Patient Representation and Fusion Modules.

Implements three multimodal fusion strategies combining Z_clinical and Z_lab:
  A. ConcatFusion: Concatenation followed by linear projection and LayerNorm.
  B. GatedFusion (Primary Method): Adaptive element-wise gate alpha = sigmoid(W[Z_clinical || Z_lab])
     producing Z_patient = alpha * Z_clinical + (1 - alpha) * Z_lab.
  C. AttentionFusion: Multi-Head Cross-Modal Attention between clinical and laboratory embeddings.

Also provides PatientRepresentationLayer as the unified representation module.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from src.patient_encoder import ClinicalEncoder
from src.temporal_encoder import FallbackLabEncoder, StaticLabEncoder, TemporalLabEncoder


class ConcatFusion(nn.Module):
    """Concatenation-based multimodal fusion.

    Formula:
      Z_patient = LayerNorm(Linear([Z_clinical || Z_lab]))
    """

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

    def forward(self, z_clinical: torch.Tensor, z_lab: torch.Tensor) -> torch.Tensor:
        """Fuse clinical and lab embeddings via concatenation.

        Args:
            z_clinical: Tensor of shape [batch_size, embedding_dim].
            z_lab: Tensor of shape [batch_size, embedding_dim].

        Returns:
            z_patient: Fused embedding of shape [batch_size, embedding_dim].
        """
        combined = torch.cat([z_clinical, z_lab], dim=-1)
        return self.projection(combined)


class GatedFusion(nn.Module):
    """Primary Multimodal Gated Fusion Module.

    Formula:
      alpha = sigmoid(W [Z_clinical || Z_lab] + b)
      Z_patient = alpha * Z_clinical + (1 - alpha) * Z_lab
    """

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        # Element-wise gate: maps 2 * embedding_dim -> embedding_dim
        self.gate_network = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self, z_clinical: torch.Tensor, z_lab: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse clinical and lab embeddings via adaptive gating.

        Args:
            z_clinical: Tensor of shape [batch_size, embedding_dim].
            z_lab: Tensor of shape [batch_size, embedding_dim].

        Returns:
            z_patient: Fused embedding of shape [batch_size, embedding_dim].
            alpha: Gate weights of shape [batch_size, embedding_dim].
        """
        concat_repr = torch.cat([z_clinical, z_lab], dim=-1)  # [B, 2D]
        alpha = self.gate_network(concat_repr)  # [B, D], values in (0, 1)
        fused = alpha * z_clinical + (1.0 - alpha) * z_lab  # [B, D]
        z_patient = self.output_norm(fused)
        return z_patient, alpha


class AttentionFusion(nn.Module):
    """Multi-Head Self/Cross-Modal Attention Fusion.

    Stacks modalities as tokens [Z_clinical, Z_lab] of shape [B, 2, D], applies
    MultiheadAttention, and pools with learned modal attention weights.
    """

    def __init__(self, embedding_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.mha = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.modal_scoring = nn.Sequential(
            nn.Linear(embedding_dim, 1),
            nn.Softmax(dim=1),
        )
        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, z_clinical: torch.Tensor, z_lab: torch.Tensor) -> torch.Tensor:
        """Fuse clinical and lab embeddings via attention.

        Args:
            z_clinical: Tensor of shape [batch_size, embedding_dim].
            z_lab: Tensor of shape [batch_size, embedding_dim].

        Returns:
            z_patient: Fused embedding of shape [batch_size, embedding_dim].
        """
        # Stack into modal sequence: [B, 2, D]
        modal_tokens = torch.stack([z_clinical, z_lab], dim=1)
        attn_out, _ = self.mha(modal_tokens, modal_tokens, modal_tokens)
        modal_tokens = self.layer_norm(modal_tokens + attn_out)

        # Learned pooling weights: [B, 2, 1]
        weights = self.modal_scoring(modal_tokens)
        z_patient = torch.sum(modal_tokens * weights, dim=1)  # [B, D]
        return z_patient


class PatientRepresentationLayer(nn.Module):
    """Unified Patient Representation Layer.

    Combines:
      - ClinicalEncoder (tabular pre-t0 features -> Z_clinical)
      - Lab Encoder (either TemporalLabEncoder or StaticLabEncoder fallback -> Z_lab)
      - Fusion layer (Gated, Concat, or Attention)

    Supports standalone clinical encoding when lab data is unavailable.
    """

    def __init__(
        self,
        clinical_input_dim: int = 45,
        lab_input_dim: int = 10,
        static_lab_dim: int = 110,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        fusion_method: Literal["gated", "concat", "attention"] = "gated",
        use_temporal_labs: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.clinical_input_dim = clinical_input_dim
        self.embedding_dim = embedding_dim
        self.fusion_method = fusion_method
        self.use_temporal_labs = use_temporal_labs

        # 1. Clinical encoder
        self.clinical_encoder = ClinicalEncoder(
            input_dim=clinical_input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        # 2. Lab encoder (Temporal or Static fallback)
        if use_temporal_labs:
            self.lab_encoder = TemporalLabEncoder(
                lab_dim=lab_input_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
        else:
            self.lab_encoder = StaticLabEncoder(
                input_dim=static_lab_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )

        # 3. Fusion module
        if fusion_method == "gated":
            self.fusion = GatedFusion(embedding_dim=embedding_dim)
        elif fusion_method == "concat":
            self.fusion = ConcatFusion(embedding_dim=embedding_dim)
        elif fusion_method == "attention":
            self.fusion = AttentionFusion(embedding_dim=embedding_dim)
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

    def forward(
        self,
        x_clinical: torch.Tensor,
        x_lab: Optional[torch.Tensor] = None,
        timestamps: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for multimodal patient representation.

        Args:
            x_clinical: Tensor of shape [B, clinical_input_dim].
            x_lab: Tensor of shape [B, L, lab_dim] (if temporal) or [B, static_lab_dim] (if static).
                   If None, returns Z_clinical directly.
            timestamps: Tensor of shape [B, L] (only used if temporal).
            padding_mask: BoolTensor of shape [B, L] (only used if temporal).

        Returns:
            Z_patient: Final patient representation of shape [B, embedding_dim].
            Z_clinical: Clinical embedding of shape [B, embedding_dim].
            Z_lab: Lab embedding of shape [B, embedding_dim] or None.
        """
        # Encode clinical features
        z_clinical = self.clinical_encoder(x_clinical)

        if x_lab is None:
            # Standalone clinical modality
            return z_clinical, z_clinical, None

        # Encode lab features
        if self.use_temporal_labs:
            if timestamps is None:
                raise ValueError("Timestamps are required for TemporalLabEncoder.")
            z_lab = self.lab_encoder(x_lab, timestamps, padding_mask=padding_mask)
        else:
            z_lab = self.lab_encoder(x_lab)

        # Fuse modalities
        if self.fusion_method == "gated":
            z_patient, _ = self.fusion(z_clinical, z_lab)
        else:
            z_patient = self.fusion(z_clinical, z_lab)

        return z_patient, z_clinical, z_lab


if __name__ == "__main__":
    B, D_clin, D_emb = 8, 45, 128
    dummy_clin = torch.randn(B, D_clin)
    dummy_lab_static = torch.randn(B, 110)

    # Test Gated Fusion
    layer = PatientRepresentationLayer(
        clinical_input_dim=45,
        static_lab_dim=110,
        embedding_dim=128,
        fusion_method="gated",
        use_temporal_labs=False,
    )
    z_pat, z_c, z_l = layer(dummy_clin, dummy_lab_static)
    print(f"GatedFusion Z_patient: {z_pat.shape}, Z_clinical: {z_c.shape}, Z_lab: {z_l.shape}")
