"""
GraphAKI Graph Neural Network Architectures.

Implements:
  1. GraphAKI_GCN: 2-layer Graph Convolutional Network with LayerNorm, GELU, and Residual connections.
  2. GraphAKI_GraphSAGE: 2-layer SAGE Network with LayerNorm, GELU, and Residual connections.
  3. GraphAKI_GATv2: Primary Single-View GATv2 with Multi-Head Attention, LayerNorm, GELU, Dropout, and Residual connections.
  4. PredictionHead: LayerNorm -> Linear -> GELU -> Dropout -> Linear -> Logit.
  5. MultiViewGraphAKI_GATv2: Multi-View GNN combining Clinical and Laboratory graph representations
     via adaptive Gated Fusion before prediction.
  6. Loss functions:
     - Weighted BCEWithLogitsLoss (train-only class weighting)
     - FocalLoss (train-only class weighting with hard-example focusing)
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv


# ═════════════════════════════════════════════════════════════════════
# 1. PREDICTION HEAD
# ═════════════════════════════════════════════════════════════════════

class PredictionHead(nn.Module):
    """Classification prediction head mapping dense embeddings to AKI logits.

    Architecture:
      Input (embedding)
        ↓
      LayerNorm(hidden_dim)
        ↓
      Linear(hidden_dim -> hidden_dim // 2)
        ↓
      GELU()
        ↓
      Dropout(dropout)
        ↓
      Linear(hidden_dim // 2 -> 1)
        ↓
      AKI logit (unscaled for BCEWithLogitsLoss)
    """

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        mid_dim = max(32, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits from embeddings.

        Args:
            x: Tensor of shape [N, hidden_dim].

        Returns:
            logits: Tensor of shape [N] (squeezed last dimension).
        """
        return self.net(x).squeeze(-1)


# ═════════════════════════════════════════════════════════════════════
# 2. SINGLE-VIEW GNN ENCODERS (GCN, SAGE, GATv2)
# ═════════════════════════════════════════════════════════════════════

class GraphAKI_GCN(nn.Module):
    """2-layer Graph Convolutional Network with LayerNorm, GELU, and Residuals."""

    def __init__(
        self,
        in_dim: int = 45,
        hidden_dim: int = 128,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.res_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()

        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Layer 1
        h1 = self.conv1(x, edge_index, edge_weight=edge_weight)
        h1 = self.norm1(h1 + self.res_proj(x))
        h1 = F.gelu(h1)
        h1 = self.dropout1(h1)

        # Layer 2
        h2 = self.conv2(h1, edge_index, edge_weight=edge_weight)
        h2 = self.norm2(h2 + h1)
        h2 = F.gelu(h2)
        h2 = self.dropout2(h2)
        return h2


class GraphAKI_GraphSAGE(nn.Module):
    """2-layer GraphSAGE Network with LayerNorm, GELU, and Residuals."""

    def __init__(
        self,
        in_dim: int = 45,
        hidden_dim: int = 128,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.res_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()

        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # SAGEConv handles edge_weight internally or aggregates uniformly
        h1 = self.conv1(x, edge_index)
        h1 = self.norm1(h1 + self.res_proj(x))
        h1 = F.gelu(h1)
        h1 = self.dropout1(h1)

        h2 = self.conv2(h1, edge_index)
        h2 = self.norm2(h2 + h1)
        h2 = F.gelu(h2)
        h2 = self.dropout2(h2)
        return h2


class GraphAKI_GATv2(nn.Module):
    """Primary Single-View GATv2 Architecture.

    Pipeline:
      Input (X)
        ↓
      GATv2Conv (heads=4, out_channels=hidden_dim//heads, concat=True)
        ↓
      LayerNorm(hidden_dim) + Residual (from projected input)
        ↓
      GELU()
        ↓
      Dropout(dropout)
        ↓
      GATv2Conv (heads=4, out_channels=hidden_dim//heads, concat=True)
        ↓
      LayerNorm(hidden_dim) + Residual (from Layer 1)
        ↓
      GELU()
        ↓
      Dropout(dropout)
        ↓
      Graph Embedding (Z_graph)
    """

    def __init__(
        self,
        in_dim: int = 45,
        hidden_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout_rate = dropout

        head_dim = hidden_dim // heads
        if head_dim * heads != hidden_dim:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}).")

        # Layer 1
        self.res_proj1 = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        self.gat1 = GATv2Conv(
            in_channels=in_dim,
            out_channels=head_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop1 = nn.Dropout(dropout)

        # Layer 2
        self.gat2 = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=head_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute GATv2 graph node embeddings.

        Args:
            x: Node features [N, in_dim].
            edge_index: Edge indices [2, E].
            edge_weight: Optional edge weights [E].

        Returns:
            z_graph: Node embeddings [N, hidden_dim].
        """
        # Layer 1
        h1 = self.gat1(x, edge_index)
        h1 = self.norm1(h1 + self.res_proj1(x))
        h1 = F.gelu(h1)
        h1 = self.drop1(h1)

        # Layer 2
        h2 = self.gat2(h1, edge_index)
        h2 = self.norm2(h2 + h1)
        h2 = F.gelu(h2)
        h2 = self.drop2(h2)
        return h2


# ═════════════════════════════════════════════════════════════════════
# 3. MULTI-VIEW GNN WITH GATED FUSION (PRIMARY MODEL)
# ═════════════════════════════════════════════════════════════════════

class MultiViewGraphAKI_GATv2(nn.Module):
    """Primary Multi-View GNN Architecture for GraphAKI.

    Encodes:
      1. Clinical Graph View via Clinical GATv2 -> Z_graph_clinical [N, hidden_dim]
      2. Laboratory Graph View via Laboratory GATv2 -> Z_graph_lab [N, hidden_dim]
      3. Multi-View Gated Fusion:
         alpha = sigmoid(W [Z_clinical || Z_lab] + b)
         Z_fused = LayerNorm(alpha * Z_clinical + (1 - alpha) * Z_lab)
      4. PredictionHead -> AKI Logits [N]
    """

    def __init__(
        self,
        clinical_in_dim: int = 45,
        lab_in_dim: int = 10,
        hidden_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.clinical_in_dim = clinical_in_dim
        self.lab_in_dim = lab_in_dim
        self.hidden_dim = hidden_dim

        # Clinical Graph GATv2
        self.clinical_gat = GraphAKI_GATv2(
            in_dim=clinical_in_dim,
            hidden_dim=hidden_dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
        )

        # Laboratory Graph GATv2
        self.lab_gat = GraphAKI_GATv2(
            in_dim=lab_in_dim,
            hidden_dim=hidden_dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
        )

        # Multi-View Gated Fusion Layer
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        # Classification Prediction Head
        self.prediction_head = PredictionHead(hidden_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        x_clinical: torch.Tensor,
        edge_index_clinical: torch.Tensor,
        edge_weight_clinical: Optional[torch.Tensor] = None,
        x_lab: Optional[torch.Tensor] = None,
        edge_index_lab: Optional[torch.Tensor] = None,
        edge_weight_lab: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Multi-view forward pass.

        Returns:
            logits: Output classification logits [N].
            z_fused: Fused multimodal graph embedding [N, hidden_dim].
            z_clinical: Clinical view graph embedding [N, hidden_dim].
            z_lab: Laboratory view graph embedding [N, hidden_dim] or None.
            alpha: Gated fusion weights [N, hidden_dim] or None.
        """
        # 1. Encode Clinical Graph
        z_clinical = self.clinical_gat(
            x=x_clinical,
            edge_index=edge_index_clinical,
            edge_weight=edge_weight_clinical,
        )

        # 2. Encode Laboratory Graph (if available)
        if x_lab is not None and edge_index_lab is not None:
            z_lab = self.lab_gat(
                x=x_lab,
                edge_index=edge_index_lab,
                edge_weight=edge_weight_lab,
            )

            # 3. Adaptive Gated Multi-View Fusion
            concat_repr = torch.cat([z_clinical, z_lab], dim=-1)  # [N, 2D]
            alpha = self.gate_network(concat_repr)  # [N, D], in (0, 1)
            fused = alpha * z_clinical + (1.0 - alpha) * z_lab
            z_fused = self.fusion_norm(fused)
        else:
            z_lab = None
            alpha = None
            z_fused = z_clinical

        # 4. Predict Logits
        logits = self.prediction_head(z_fused)  # [N]
        return logits, z_fused, z_clinical, z_lab, alpha


# ═════════════════════════════════════════════════════════════════════
# 4. LOSS FUNCTIONS (CLASS IMBALANCE HANDLING)
# ═════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """Binary Focal Loss for severe class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss from raw logits."""
        targets = targets.float()
        p = torch.sigmoid(logits)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_factor = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        modulating_factor = (1.0 - p_t) ** self.gamma

        focal_loss = alpha_factor * modulating_factor * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


if __name__ == "__main__":
    N, D_clin, D_lab, H = 32, 45, 10, 128
    x_c = torch.randn(N, D_clin)
    x_l = torch.randn(N, D_lab)
    # Complete dummy graph
    src = torch.arange(N).repeat_interleave(5)
    dst = torch.randint(0, N, (N * 5,))
    ei = torch.stack([src, dst], dim=0)

    model = MultiViewGraphAKI_GATv2(clinical_in_dim=D_clin, lab_in_dim=D_lab, hidden_dim=H, heads=4)
    logits, z_f, z_c, z_l, alpha = model(x_c, ei, None, x_l, ei, None)

    print(f"MultiViewGraphAKI_GATv2 forward pass test:")
    print(f"  Logits shape: {logits.shape} (Expected: [{N}])")
    print(f"  Fused representation: {z_f.shape} (Expected: [{N}, {H}])")
    print(f"  Gate alpha range: [{alpha.min().item():.3f}, {alpha.max().item():.3f}]")
