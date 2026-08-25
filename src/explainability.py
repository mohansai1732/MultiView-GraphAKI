"""
GraphAKI Explainability Module.

Implements:
  1. GraphAKI-MV Feature Attribution: Gradient-based integrated saliency and neighbor attribution
     for Graph Neural Networks.
  2. XGBoost SHAP Explanation: Computes SHAP values using TreeExplainer.
  3. Feature Importance Comparison: Side-by-side publication plot comparing
     Tree-based (SHAP) vs Graph-based (GATv2 Integrated Saliency) attributions.

Documentation standard:
  "Features associated with model prediction" (strictly non-causal terminology).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.gnn_models import MultiViewGraphAKI_GATv2

PLOTS_DIR = PROJECT_ROOT / "results" / "plots"


def explain_gnn_predictions(
    model: torch.nn.Module,
    test_clin_g: Data,
    test_lab_g: Data,
    clin_feature_names: list,
    lab_feature_names: list,
) -> tuple[pd.DataFrame, dict]:
    """Extract Integrated Gradients-like saliency from trained GNN for both views."""
    model.eval()

    x_c = test_clin_g.x.clone().requires_grad_(True)
    x_l = test_lab_g.x.clone().requires_grad_(True)

    logits, _, _, _, alpha = model(
        x_clinical=x_c,
        edge_index_clinical=test_clin_g.edge_index,
        edge_weight_clinical=test_clin_g.edge_weight,
        x_lab=x_l,
        edge_index_lab=test_lab_g.edge_index,
        edge_weight_lab=test_lab_g.edge_weight,
    )

    test_mask = test_clin_g.test_mask
    test_logits = logits[test_mask]

    # Compute gradients
    test_logits.sum().backward()

    # Integrated saliency: |x * grad|
    saliency_c = (x_c.grad[test_mask] * x_c[test_mask]).abs().mean(dim=0).detach().cpu().numpy()
    saliency_l = (x_l.grad[test_mask] * x_l[test_mask]).abs().mean(dim=0).detach().cpu().numpy()

    df_c = pd.DataFrame({"Feature": clin_feature_names, "GraphAKI_Importance": saliency_c})
    df_l = pd.DataFrame({"Feature": lab_feature_names, "GraphAKI_Importance": saliency_l})
    
    df_saliency = pd.concat([df_c, df_l]).sort_values(by="GraphAKI_Importance", ascending=False)

    max_imp = df_saliency["GraphAKI_Importance"].max()
    if max_imp > 0:
        df_saliency["GraphAKI_Normalized"] = df_saliency["GraphAKI_Importance"] / max_imp
    else:
        df_saliency["GraphAKI_Normalized"] = 0.0

    return df_saliency, {"alpha_mean": alpha[test_mask].mean(dim=0).detach().cpu().numpy() if alpha is not None else None}


def explain_xgboost_shap(
    xgb_model: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
) -> pd.DataFrame:
    """Compute SHAP values for XGBoost model."""
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)

    # Mean absolute SHAP value per feature
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

    df_shap = pd.DataFrame({
        "Feature": feature_names,
        "XGBoost_SHAP": mean_abs_shap,
    }).sort_values(by="XGBoost_SHAP", ascending=False)

    max_shap = df_shap["XGBoost_SHAP"].max()
    if max_shap > 0:
        df_shap["XGBoost_Normalized"] = df_shap["XGBoost_SHAP"] / max_shap
    else:
        df_shap["XGBoost_Normalized"] = 0.0

    return df_shap


def plot_comparative_feature_importance(
    df_gnn: pd.DataFrame,
    df_shap: pd.DataFrame,
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Plot comparative feature importance between XGBoost (SHAP) and GraphAKI-MV."""
    merged = pd.merge(df_shap, df_gnn, on="Feature")
    # Sort by XGBoost importance top N
    merged = merged.sort_values(by="XGBoost_Normalized", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFBFC")

    y_pos = np.arange(len(merged))
    bar_height = 0.38

    ax.barh(y_pos + bar_height / 2, merged["XGBoost_Normalized"], height=bar_height, color="#2980B9", label="XGBoost (Mean |SHAP|)")
    ax.barh(y_pos - bar_height / 2, merged["GraphAKI_Normalized"], height=bar_height, color="#8E44AD", label="GraphAKI-MV (GATv2 Saliency)")

    # Format feature names
    formatted_labels = [f.replace("_", " ").title() for f in merged["Feature"]]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(formatted_labels, fontsize=9.5)
    ax.set_xlabel("Relative Feature Attribution (Normalized [0, 1])", fontsize=11, fontweight="bold")
    ax.set_title("Comparative Clinical Feature Attribution:\nXGBoost (Tree SHAP) vs. GraphAKI-MV (Multi-View GNN)", fontsize=13, fontweight="bold")

    ax.legend(loc="lower right", framealpha=0.9, fontsize=10)
    ax.grid(True, axis="x", alpha=0.3, color="#D5D8DC")
    ax.set_xlim(0, 1.12)

    # Value annotations
    for i, (val_xgb, val_gnn) in enumerate(zip(merged["XGBoost_Normalized"], merged["GraphAKI_Normalized"])):
        ax.text(val_xgb + 0.015, i + bar_height / 2, f"{val_xgb:.2f}", va="center", fontsize=8, color="#2980B9", fontweight="bold")
        ax.text(val_gnn + 0.015, i - bar_height / 2, f"{val_gnn:.2f}", va="center", fontsize=8, color="#8E44AD", fontweight="bold")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved comparative feature importance plot: {output_path}")
    return output_path
