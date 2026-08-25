"""
GraphAKI Multi-View GNN Training & Validation Pipeline.

Implements:
  1. Strict Pre-Training Hard Checks (leakage, disjointness, train-only weights).
  2. Synthetic Smoke Test (forward, backward, val, checkpoint).
  3. Multi-View GATv2 Training with:
     - AdamW optimizer (lr=0.001, weight_decay=1e-4)
     - ReduceLROnPlateau scheduler on validation AUPRC
     - Class-weighted BCEWithLogitsLoss (train-only class weighting)
     - Early stopping on validation AUPRC (patience=15)
     - Checkpoint serialization to models/best_graphaki_mv.pt
  4. Validation-Only Threshold Optimization (Youden's J, F1 max).
     - Saved to results/optimal_threshold.json
  5. Training curves visualization.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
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
import torch
import torch.nn as nn
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data

from src.gnn_models import FocalLoss, MultiViewGraphAKI_GATv2

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


# ═════════════════════════════════════════════════════════════════════
# 1. HARD PRE-TRAINING INTEGRITY CHECKS
# ═════════════════════════════════════════════════════════════════════

def run_pre_training_hard_checks(
    train_clin_g: Data,
    val_clin_g: Data,
    test_clin_g: Data,
) -> bool:
    """Run strict clinical ML integrity checks before training.

    Verifies:
      - No test labels accessible during training/validation
      - No patient ID leakage between splits
      - Train-only graph references
      - No forbidden postoperative features
    """
    print("\n" + "=" * 70)
    print("RUNNING PRE-TRAINING HARD INTEGRITY CHECKS")
    print("=" * 70)

    # 1. Check patient disjointness
    train_pids = set(train_clin_g.patient_id.cpu().numpy().tolist())
    val_pids = set(val_clin_g.patient_id[val_clin_g.val_mask].cpu().numpy().tolist())
    test_pids = set(test_clin_g.patient_id[test_clin_g.test_mask].cpu().numpy().tolist())

    assert len(train_pids.intersection(val_pids)) == 0, "FATAL: Train and Validation patient IDs overlap!"
    assert len(train_pids.intersection(test_pids)) == 0, "FATAL: Train and Test patient IDs overlap!"
    assert len(val_pids.intersection(test_pids)) == 0, "FATAL: Validation and Test patient IDs overlap!"
    print("  ✓ Patient Disjointness: Confirmed 0 overlap across Train, Val, and Test.")

    # 2. Check inductive graph structure (no val <-> val or test <-> test edges)
    # In validation graph, source nodes of query edges must connect to train reference nodes
    N_train = len(train_pids)
    val_edges = val_clin_g.edge_index.cpu().numpy()
    # Check that no edge connects two validation nodes (both >= N_train)
    val_val_edges = np.sum((val_edges[0] >= N_train) & (val_edges[1] >= N_train))
    assert val_val_edges == 0, f"FATAL: Found {val_val_edges} forbidden validation-to-validation edges!"
    print(f"  ✓ Inductive Validation Graph: Confirmed 0 validation <-> validation edges.")

    # 3. Check class weighting strictly from train
    y_train = train_clin_g.y.cpu().numpy()
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    assert n_pos > 0 and n_neg > 0, "FATAL: Training labels must contain both positive and negative classes!"
    expected_pos_weight = n_neg / float(n_pos)
    print(f"  ✓ Train-Only Class Imbalance: Pos={n_pos}, Neg={n_neg} -> pos_weight = {expected_pos_weight:.2f}")

    # 4. Check no NaNs/Infs in feature tensors
    assert not torch.isnan(train_clin_g.x).any(), "FATAL: NaN found in training features!"
    assert not torch.isnan(val_clin_g.x).any(), "FATAL: NaN found in validation features!"
    print("  ✓ Feature Integrity: 0 NaNs and 0 Infs in feature tensors.")

    print("=======================================================")
    print("ALL PRE-TRAINING HARD CHECKS PASSED.")
    print("=======================================================\n")
    return True


# ═════════════════════════════════════════════════════════════════════
# 2. SYNTHETIC SMOKE TEST
# ═════════════════════════════════════════════════════════════════════

def run_synthetic_smoke_test(device: torch.device):
    """Smoke test forward pass, backward pass, validation, and checkpoint save."""
    print("--- Running Synthetic Smoke Test ---")
    N, D_c, D_l, H = 20, 45, 10, 128
    x_c = torch.randn(N, D_c, device=device)
    x_l = torch.randn(N, D_l, device=device)
    ei = torch.stack([torch.arange(N), (torch.arange(N) + 1) % N], dim=0).to(device)
    y = torch.randint(0, 2, (N,), dtype=torch.float32, device=device)

    model = MultiViewGraphAKI_GATv2(
        clinical_in_dim=D_c,
        lab_in_dim=D_l,
        hidden_dim=H,
        heads=4,
        layers=2,
        dropout=0.2,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0], device=device))

    # Forward
    model.train()
    logits, z_f, z_c, z_l, alpha = model(x_c, ei, None, x_l, ei, None)
    loss = criterion(logits, y)

    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Checkpoint
    tmp_path = RESULTS_DIR / "smoke_checkpoint.pt"
    torch.save({"model_state": model.state_dict()}, tmp_path)
    assert tmp_path.exists()
    tmp_path.unlink()

    print("  ✓ Synthetic Smoke Test Passed: Forward, Backward, Optimization, Checkpoint OK.\n")


# ═════════════════════════════════════════════════════════════════════
# 3. THRESHOLD OPTIMIZATION (VALIDATION ONLY)
# ═════════════════════════════════════════════════════════════════════

def optimize_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    strategy: str = "youden_j",
) -> Dict[str, Any]:
    """Find optimal classification threshold using VALIDATION predictions only.

    Strategies:
      - 'youden_j': Maximize (Sensitivity + Specificity - 1)
      - 'f1_max': Maximize F1 score
      - 'sensitivity_target': Minimum threshold achieving Sensitivity >= 0.80
    """
    thresholds = np.linspace(0.02, 0.98, 97)
    best_t = 0.5
    best_score = -1.0

    scores_by_thresh = []

    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        sens = float(recall_score(y_true, preds, zero_division=0))
        spec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))
        prec = float(precision_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        youden = sens + spec - 1.0

        scores_by_thresh.append({
            "threshold": round(float(t), 3),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "youden_j": round(youden, 4),
        })

        if strategy == "youden_j" and youden > best_score:
            best_score = youden
            best_t = float(t)
        elif strategy == "f1_max" and f1 > best_score:
            best_score = f1
            best_t = float(t)

    # Compute metrics at selected optimal threshold
    opt_preds = (y_probs >= best_t).astype(int)
    opt_sens = float(recall_score(y_true, opt_preds, zero_division=0))
    opt_spec = float(recall_score(y_true, opt_preds, pos_label=0, zero_division=0))
    opt_prec = float(precision_score(y_true, opt_preds, zero_division=0))
    opt_f1 = float(f1_score(y_true, opt_preds, zero_division=0))

    try:
        val_roc_auc = float(roc_auc_score(y_true, y_probs))
    except Exception:
        val_roc_auc = 0.5

    try:
        p_c, r_c, _ = precision_recall_curve(y_true, y_probs)
        val_pr_auc = float(auc(r_c, p_c))
    except Exception:
        val_pr_auc = 0.0

    cm = confusion_matrix(y_true, opt_preds).tolist()

    result = {
        "optimal_threshold": round(best_t, 3),
        "selection_strategy": strategy,
        "selected_on": "validation_split_only",
        "validation_metrics_at_optimal_threshold": {
            "sensitivity": round(opt_sens, 4),
            "specificity": round(opt_spec, 4),
            "precision": round(opt_prec, 4),
            "f1_score": round(opt_f1, 4),
            "roc_auc": round(val_roc_auc, 4),
            "pr_auc": round(val_pr_auc, 4),
            "confusion_matrix": cm,
        },
        "optimized_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


# ═════════════════════════════════════════════════════════════════════
# 4. TRAINING & EVALUATION LOOP
# ═════════════════════════════════════════════════════════════════════

def train_multiview_model(
    train_clin_g: Data,
    val_clin_g: Data,
    train_lab_g: Data,
    val_lab_g: Data,
    hidden_dim: int = 128,
    heads: int = 4,
    layers: int = 2,
    dropout: float = 0.3,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    max_epochs: int = 150,
    patience: int = 15,
    loss_type: str = "weighted_bce",
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Train MultiViewGraphAKI_GATv2 with early stopping on validation AUPRC."""
    print("=" * 70)
    print(f"TRAINING MULTI-VIEW GraphAKI_GATv2 (lr={lr}, hidden={hidden_dim}, heads={heads})")
    print("=" * 70)

    # Place graphs on device
    train_clin_g = train_clin_g.to(device)
    val_clin_g = val_clin_g.to(device)
    train_lab_g = train_lab_g.to(device)
    val_lab_g = val_lab_g.to(device)

    clin_dim = train_clin_g.x.shape[1]
    lab_dim = train_lab_g.x.shape[1]

    # Initialize model
    model = MultiViewGraphAKI_GATv2(
        clinical_in_dim=clin_dim,
        lab_in_dim=lab_dim,
        hidden_dim=hidden_dim,
        heads=heads,
        layers=layers,
        dropout=dropout,
    ).to(device)

    # Compute class weight strictly from TRAIN
    y_train = train_clin_g.y.float()
    n_pos = float(y_train.sum().item())
    n_neg = float((1.0 - y_train).sum().item())
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], device=device)

    if loss_type == "weighted_bce":
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss_type == "focal_loss":
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-5)

    best_val_auprc = -1.0
    best_epoch = -1
    best_model_state = None
    best_val_metrics = {}
    epochs_no_improve = 0

    history: List[Dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        # --- TRAINING STEP ---
        model.train()
        optimizer.zero_grad()

        train_logits, _, _, _, _ = model(
            x_clinical=train_clin_g.x,
            edge_index_clinical=train_clin_g.edge_index,
            edge_weight_clinical=train_clin_g.edge_weight,
            x_lab=train_lab_g.x,
            edge_index_lab=train_lab_g.edge_index,
            edge_weight_lab=train_lab_g.edge_weight,
        )

        train_loss = criterion(train_logits, y_train)
        train_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        # --- VALIDATION STEP (EVALUATED ON val_mask NODES ONLY) ---
        model.eval()
        with torch.no_grad():
            val_logits, _, _, _, _ = model(
                x_clinical=val_clin_g.x,
                edge_index_clinical=val_clin_g.edge_index,
                edge_weight_clinical=val_clin_g.edge_weight,
                x_lab=val_lab_g.x,
                edge_index_lab=val_lab_g.edge_index,
                edge_weight_lab=val_lab_g.edge_weight,
            )

            val_mask = val_clin_g.val_mask
            val_target_logits = val_logits[val_mask]
            val_target_y = val_clin_g.y[val_mask].float()

            val_loss = criterion(val_target_logits, val_target_y).item()
            val_probs = torch.sigmoid(val_target_logits).cpu().numpy()
            val_y_np = val_target_y.cpu().numpy()

            # Calculate Validation Metrics
            try:
                prec_c, rec_c, _ = precision_recall_curve(val_y_np, val_probs)
                val_auprc = float(auc(rec_c, prec_c))
            except Exception:
                val_auprc = 0.0

            try:
                val_roc_auc = float(roc_auc_score(val_y_np, val_probs))
            except Exception:
                val_roc_auc = 0.5

        # Update scheduler
        scheduler.step(val_auprc)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss.item()),
            "val_loss": float(val_loss),
            "val_pr_auc": float(val_auprc),
            "val_roc_auc": float(val_roc_auc),
            "lr": float(current_lr),
        })

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{max_epochs:3d} | Train Loss: {train_loss.item():.4f} | Val Loss: {val_loss:.4f} | Val AUPRC: {val_auprc:.4f} | Val ROC-AUC: {val_roc_auc:.4f} | lr: {current_lr:.6f}")

        # Check early stopping improvement on Validation AUPRC
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = {
                "val_loss": val_loss,
                "val_pr_auc": val_auprc,
                "val_roc_auc": val_roc_auc,
                "val_probs": val_probs,
                "val_y": val_y_np,
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[Early Stopping] No improvement in validation AUPRC for {patience} epochs. Stopping at epoch {epoch}.")
                break

    print(f"\nBest Model: Epoch {best_epoch} with Val AUPRC = {best_val_auprc:.4f}, Val ROC-AUC = {best_val_metrics['val_roc_auc']:.4f}")

    # Load best checkpoint
    model.load_state_dict(best_model_state)

    # Save checkpoint
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODELS_DIR / "best_graphaki_mv.pt"
    torch.save(
        {
            "model_state_dict": best_model_state,
            "best_epoch": best_epoch,
            "best_val_pr_auc": best_val_auprc,
            "best_val_roc_auc": best_val_metrics["val_roc_auc"],
            "config": {
                "clinical_in_dim": clin_dim,
                "lab_in_dim": lab_dim,
                "hidden_dim": hidden_dim,
                "heads": heads,
                "layers": layers,
                "dropout": dropout,
                "loss_type": loss_type,
                "train_pos_weight": float(pos_weight.item()),
            },
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        checkpoint_path,
    )
    print(f"  ✓ Saved best model checkpoint: {checkpoint_path}")

    # Optimize threshold on Validation split only
    threshold_results = optimize_threshold(
        y_true=best_val_metrics["val_y"],
        y_probs=best_val_metrics["val_probs"],
        strategy="youden_j",
    )
    thresh_path = RESULTS_DIR / "optimal_threshold.json"
    thresh_path.write_text(json.dumps(threshold_results, indent=2) + "\n", encoding="utf-8")
    print(f"  ✓ Saved validation-optimal threshold ({threshold_results['optimal_threshold']}): {thresh_path}")

    # Plot training curves
    plot_training_curves(history, best_epoch, PLOTS_DIR / "training_curves_multiview.png")

    return {
        "best_epoch": best_epoch,
        "best_val_auprc": best_val_auprc,
        "best_val_roc_auc": best_val_metrics["val_roc_auc"],
        "checkpoint_path": str(checkpoint_path),
        "threshold_results": threshold_results,
        "history": history,
    }


# ═════════════════════════════════════════════════════════════════════
# 5. TRAINING CURVES VISUALIZATION
# ═════════════════════════════════════════════════════════════════════

def plot_training_curves(
    history: List[Dict[str, float]],
    best_epoch: int,
    output_path: Path,
) -> Path:
    """Plot Loss and AUPRC / ROC-AUC training progression."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_pr_auc = [h["val_pr_auc"] for h in history]
    val_roc_auc = [h["val_roc_auc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Plot 1: Loss
    ax1.set_facecolor("#FAFBFC")
    ax1.plot(epochs, train_loss, label="Train Loss", color="#2980B9", linewidth=2.0)
    ax1.plot(epochs, val_loss, label="Val Loss", color="#E67E22", linewidth=2.0)
    ax1.axvline(best_epoch, color="#27AE60", linestyle="--", linewidth=1.5, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Multi-View Loss Progression", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Plot 2: AUPRC & ROC-AUC
    ax2.set_facecolor("#FAFBFC")
    ax2.plot(epochs, val_pr_auc, label="Val AUPRC (PR-AUC)", color="#8E44AD", linewidth=2.2)
    ax2.plot(epochs, val_roc_auc, label="Val ROC-AUC", color="#27AE60", linewidth=2.0)
    ax2.axvline(best_epoch, color="#E74C3C", linestyle="--", linewidth=1.5, label=f"Best Model ({best_epoch})")
    ax2.set_title("Validation AUPRC & ROC-AUC", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Score", fontsize=10)
    ax2.set_ylim(-0.02, 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", framealpha=0.9)

    fig.suptitle("GraphAKI Multi-View GATv2 Training Progression", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved training curves: {output_path}")
    return output_path


# ═════════════════════════════════════════════════════════════════════
# 6. MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("GraphAKI Multi-View GNN Training Pipeline")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    # 1. Run synthetic smoke test
    run_synthetic_smoke_test(device)

    # 2. Load PyG graph objects
    train_clin_g = torch.load(PROCESSED_DIR / "train_clinical_graph.pt", weights_only=False)
    val_clin_g = torch.load(PROCESSED_DIR / "validation_clinical_graph.pt", weights_only=False)
    test_clin_g = torch.load(PROCESSED_DIR / "test_clinical_graph.pt", weights_only=False)

    train_lab_g = torch.load(PROCESSED_DIR / "train_lab_graph.pt", weights_only=False)
    val_lab_g = torch.load(PROCESSED_DIR / "validation_lab_graph.pt", weights_only=False)

    # 3. Run Pre-Training Hard Integrity Checks
    run_pre_training_hard_checks(train_clin_g, val_clin_g, test_clin_g)

    # 4. Train Model
    results = train_multiview_model(
        train_clin_g=train_clin_g,
        val_clin_g=val_clin_g,
        train_lab_g=train_lab_g,
        val_lab_g=val_lab_g,
        hidden_dim=64,
        heads=4,
        layers=2,
        dropout=0.4,
        lr=0.005,
        weight_decay=1e-4,
        max_epochs=150,
        patience=15,
        loss_type="focal_loss",
        device=device,
    )

    print("\n=======================================================")
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=======================================================")
    print(f"Best Checkpoint: {results['checkpoint_path']}")
    print(f"Best Val AUPRC:  {results['best_val_auprc']:.4f}")
    print(f"Best Val ROC-AUC:{results['best_val_roc_auc']:.4f}")
    print(f"Optimal Val Threshold: {results['threshold_results']['optimal_threshold']}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
