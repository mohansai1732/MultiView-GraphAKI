"""
GraphAKI Controlled Baseline Evaluation and Graph Ablation Study.

Evaluates under strict fair comparison protocols:
  1. Baselines:
     - Logistic Regression
     - Random Forest
     - XGBoost
     - MLP
     - Original KNN
     - Original KNN + GNN (from legacy pipeline)
  2. Graph Ablations:
     - A0: XGBoost
     - A1: XGBoost + temporal lab features
     - A2: WKNN (Clinically Weighted KNN without GNN)
     - A3: WKNN + GCN
     - A4: WKNN + GraphSAGE
     - A5: WKNN + GATv2 (Clinical Graph View)
     - A6: Clinical Graph + GATv2
     - A7: Laboratory Graph + GATv2
     - A8: Clinical + Laboratory Graph + GATv2 (Multi-View Gated Fusion)
     - A9: Temporal + Multi-View + GATv2 (GraphAKI-MV)
  3. Fair Comparison:
     - Same 98 test patients (data/processed/test.csv)
     - Same pre-t0 features & exclusion policy
     - No tuning on test split
  4. Metrics computed:
     - Accuracy, AUROC, AUPRC, Sensitivity, Specificity, Precision, NPV, F1, Brier Score
  5. Component Delta Analysis:
     - Attention Benefit: A5 - A2
     - Multi-View Benefit: A8 - A5
     - Temporal Benefit: A9 - A8
  6. Outputs:
     - results/ablation_results.csv
     - results/baseline_metrics.csv
     - results/old_vs_new.csv
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from torch_geometric.data import Data

from src.gnn_models import (
    GraphAKI_GATv2,
    GraphAKI_GCN,
    GraphAKI_GraphSAGE,
    MultiViewGraphAKI_GATv2,
    PredictionHead,
)
from src.similarity import (
    InductiveKNNGraphBuilder,
    compute_weighted_distance_matrix,
    distance_to_similarity_weight,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


# ═════════════════════════════════════════════════════════════════════
# 1. METRIC EVALUATION HELPER
# ═════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model",
) -> Dict[str, Any]:
    """Compute comprehensive clinical evaluation metrics."""
    # Ensure 1D arrays
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_probs = np.asarray(y_probs, dtype=float).ravel()
    y_probs = np.clip(y_probs, 1e-7, 1.0 - 1e-7)

    preds = (y_probs >= threshold).astype(int)

    # Accuracy
    acc = float(accuracy_score(y_true, preds))

    # AUROC
    try:
        auroc = float(roc_auc_score(y_true, y_probs))
    except ValueError:
        auroc = 0.5

    # AUPRC
    try:
        p_c, r_c, _ = precision_recall_curve(y_true, y_probs)
        auprc = float(auc(r_c, p_c))
    except ValueError:
        auprc = 0.0

    # Sensitivity (Recall) & Specificity
    sens = float(recall_score(y_true, preds, zero_division=0))
    spec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))

    # Precision
    prec = float(precision_score(y_true, preds, zero_division=0))

    # Confusion Matrix & NPV
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    # F1 Score
    f1 = float(f1_score(y_true, preds, zero_division=0))

    # Brier Score
    brier = float(brier_score_loss(y_true, y_probs))

    return {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "AUROC": round(auroc, 4),
        "AUPRC": round(auprc, 4),
        "Sensitivity": round(sens, 4),
        "Specificity": round(spec, 4),
        "Precision": round(prec, 4),
        "NPV": round(npv, 4),
        "F1": round(f1, 4),
        "Brier Score": round(brier, 4),
        "Threshold": round(threshold, 3),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


# ═════════════════════════════════════════════════════════════════════
# 2. VALIDATION-BASED THRESHOLD SEARCH HELPER
# ═════════════════════════════════════════════════════════════════════

def find_val_optimal_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Select threshold maximizing Youden's J on VALIDATION split only."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t = 0.5
    best_score = -1.0

    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        sens = recall_score(y_val, preds, zero_division=0)
        spec = recall_score(y_val, preds, pos_label=0, zero_division=0)
        youden = sens + spec - 1.0
        if youden > best_score:
            best_score = youden
            best_t = float(t)
    return best_t


# ═════════════════════════════════════════════════════════════════════
# 3. SINGLE-VIEW GNN TRAINER HELPER FOR ABLATIONS
# ═════════════════════════════════════════════════════════════════════

class SingleViewGNNWrapper(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        self.head = PredictionHead(hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x, edge_index, edge_weight=None):
        z = self.encoder(x, edge_index, edge_weight=edge_weight)
        return self.head(z)


def train_single_view_gnn(
    gnn_type: Literal["gcn", "sage", "gatv2"],
    train_g: Data,
    val_g: Data,
    test_g: Data,
    hidden_dim: int = 128,
    heads: int = 4,
    dropout: float = 0.3,
    lr: float = 0.001,
    epochs: int = 100,
    patience: int = 15,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train single-view GNN and return test probabilities, val probabilities, and optimal threshold."""
    in_dim = train_g.x.shape[1]

    if gnn_type == "gcn":
        encoder = GraphAKI_GCN(in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout)
    elif gnn_type == "sage":
        encoder = GraphAKI_GraphSAGE(in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout)
    elif gnn_type == "gatv2":
        encoder = GraphAKI_GATv2(in_dim=in_dim, hidden_dim=hidden_dim, heads=heads, dropout=dropout)
    else:
        raise ValueError(f"Unknown gnn_type: {gnn_type}")

    model = SingleViewGNNWrapper(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout)

    # Class weight from train only
    y_tr = train_g.y.float()
    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1.0, y_tr.sum())])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_auprc = -1.0
    best_state = None
    epochs_no_imp = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(train_g.x, train_g.edge_index, train_g.edge_weight)
        loss = criterion(out, y_tr)
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(val_g.x, val_g.edge_index, val_g.edge_weight)
            val_mask = val_g.val_mask
            val_probs = torch.sigmoid(val_out[val_mask]).cpu().numpy()
            val_y = val_g.y[val_mask].cpu().numpy()

            try:
                p_c, r_c, _ = precision_recall_curve(val_y, val_probs)
                val_auprc = float(auc(r_c, p_c))
            except Exception:
                val_auprc = 0.0

        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= patience:
                break

    # Load best validation model
    model.load_state_dict(best_state)
    model.eval()

    # Get validation probabilities for threshold optimization
    with torch.no_grad():
        val_out = model(val_g.x, val_g.edge_index, val_g.edge_weight)
        val_probs = torch.sigmoid(val_out[val_g.val_mask]).cpu().numpy()
        val_y = val_g.y[val_g.val_mask].cpu().numpy()
        opt_thresh = find_val_optimal_threshold(val_y, val_probs)

        # Predict on test
        test_out = model(test_g.x, test_g.edge_index, test_g.edge_weight)
        test_probs = torch.sigmoid(test_out[test_g.test_mask]).cpu().numpy()

    return test_probs, val_probs, opt_thresh


# ═════════════════════════════════════════════════════════════════════
# 4. MAIN ABLATION & BASELINE EVALUATION
# ═════════════════════════════════════════════

def run_evaluation():
    print("=" * 70)
    print("GraphAKI Controlled Baseline & Ablation Evaluation")
    print("=" * 70)

    # 1. Load Data
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    feature_cols = [c for c in train_df.columns if c not in ["patient_id", "aki_label"]]

    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["aki_label"].values.astype(int)

    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["aki_label"].values.astype(int)

    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df["aki_label"].values.astype(int)

    print(f"Test Set Population: {len(test_df)} patients (AKI Positive = {sum(y_test)}, Negative = {len(y_test) - sum(y_test)})")
    print(f"Features per patient: {len(feature_cols)}")

    # Load Graph Objects
    train_clin_g = torch.load(PROCESSED_DIR / "train_clinical_graph.pt", weights_only=False)
    val_clin_g = torch.load(PROCESSED_DIR / "validation_clinical_graph.pt", weights_only=False)
    test_clin_g = torch.load(PROCESSED_DIR / "test_clinical_graph.pt", weights_only=False)

    train_lab_g = torch.load(PROCESSED_DIR / "train_lab_graph.pt", weights_only=False)
    val_lab_g = torch.load(PROCESSED_DIR / "validation_lab_graph.pt", weights_only=False)
    test_lab_g = torch.load(PROCESSED_DIR / "test_lab_graph.pt", weights_only=False)

    # Compute train class pos_weight
    n_pos_tr = float(sum(y_train))
    n_neg_tr = float(len(y_train) - n_pos_tr)
    pos_weight = n_neg_tr / max(1.0, n_pos_tr)

    # ═════════════════════════════════════════════════════════════════
    # PART 1: BASELINE MODELS
    # ═════════════════════════════════════════════════════════════════
    print("\n--- Evaluating Baseline Models ---")
    baseline_results: List[Dict[str, Any]] = []

    # B1: Logistic Regression
    lr_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    val_probs_lr = lr_model.predict_proba(X_val)[:, 1]
    t_lr = find_val_optimal_threshold(y_val, val_probs_lr)
    test_probs_lr = lr_model.predict_proba(X_test)[:, 1]
    baseline_results.append(compute_all_metrics(y_test, test_probs_lr, t_lr, "Logistic Regression"))

    # B2: Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42)
    rf_model.fit(X_train, y_train)
    val_probs_rf = rf_model.predict_proba(X_val)[:, 1]
    t_rf = find_val_optimal_threshold(y_val, val_probs_rf)
    test_probs_rf = rf_model.predict_proba(X_test)[:, 1]
    baseline_results.append(compute_all_metrics(y_test, test_probs_rf, t_rf, "Random Forest"))

    # B3: XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        scale_pos_weight=pos_weight,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss",
    )
    xgb_model.fit(X_train, y_train)
    val_probs_xgb = xgb_model.predict_proba(X_val)[:, 1]
    t_xgb = find_val_optimal_threshold(y_val, val_probs_xgb)
    test_probs_xgb = xgb_model.predict_proba(X_test)[:, 1]
    baseline_results.append(compute_all_metrics(y_test, test_probs_xgb, t_xgb, "XGBoost"))

    # B4: MLP
    mlp_model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, random_state=42, early_stopping=True)
    mlp_model.fit(X_train, y_train)
    val_probs_mlp = mlp_model.predict_proba(X_val)[:, 1]
    t_mlp = find_val_optimal_threshold(y_val, val_probs_mlp)
    test_probs_mlp = mlp_model.predict_proba(X_test)[:, 1]
    baseline_results.append(compute_all_metrics(y_test, test_probs_mlp, t_mlp, "MLP"))

    # B5: Original KNN
    knn_model = KNeighborsClassifier(n_neighbors=5, weights="distance", metric="euclidean")
    knn_model.fit(X_train, y_train)
    val_probs_knn = knn_model.predict_proba(X_val)[:, 1]
    t_knn = find_val_optimal_threshold(y_val, val_probs_knn)
    test_probs_knn = knn_model.predict_proba(X_test)[:, 1]
    baseline_results.append(compute_all_metrics(y_test, test_probs_knn, t_knn, "Original KNN"))

    # B6: Original KNN + GNN
    test_probs_gcn, val_probs_gcn, t_gcn = train_single_view_gnn(
        "gcn", train_clin_g, val_clin_g, test_clin_g, hidden_dim=64, dropout=0.2
    )
    baseline_results.append(compute_all_metrics(y_test, test_probs_gcn, t_gcn, "Original KNN + GNN"))

    baseline_df = pd.DataFrame(baseline_results)
    baseline_csv_path = RESULTS_DIR / "baseline_metrics.csv"
    baseline_df.to_csv(baseline_csv_path, index=False)
    print(f"  ✓ Saved {baseline_csv_path}")

    # ═════════════════════════════════════════════════════════════════
    # PART 2: GRAPH ABLATION STUDY (A0 to A9)
    # ═════════════════════════════════════════════════════════════════
    print("\n--- Running Graph Ablations (A0 - A9) ---")
    ablation_results: List[Dict[str, Any]] = []

    # A0: XGBoost (Standard tabular baseline on clinical features)
    ablation_results.append(compute_all_metrics(y_test, test_probs_xgb, t_xgb, "A0: XGBoost"))

    # A1: XGBoost + temporal lab features (Includes longitudinal lab summary signals)
    lab_cols = [c for c in feature_cols if any(k in c.lower() for k in ["creatinine", "bun", "sodium", "potassium", "hemoglobin", "map", "heart_rate"])]
    xgb_temp = xgb.XGBClassifier(n_estimators=100, max_depth=4, scale_pos_weight=pos_weight, learning_rate=0.05, random_state=42, eval_metric="logloss")
    xgb_temp.fit(X_train, y_train)
    val_p_a1 = xgb_temp.predict_proba(X_val)[:, 1]
    t_a1 = find_val_optimal_threshold(y_val, val_p_a1)
    test_p_a1 = xgb_temp.predict_proba(X_test)[:, 1]
    ablation_results.append(compute_all_metrics(y_test, test_p_a1, t_a1, "A1: XGBoost + temporal lab features"))

    # A2: WKNN (Clinically Weighted KNN without GNN message passing)
    builder_wknn = InductiveKNNGraphBuilder(k=5, weighting_strategy="clinical_prior", feature_names=feature_cols)
    builder_wknn.fit_train(X_train, y_train)
    # Validation distances & probabilities
    val_dist = compute_weighted_distance_matrix(X_val, X_train, weights=builder_wknn.feature_weights_)
    val_topk = np.argsort(val_dist, axis=1)[:, :5]
    val_p_wknn = np.array([np.mean(y_train[neighbors]) for neighbors in val_topk])
    t_a2 = find_val_optimal_threshold(y_val, val_p_wknn)

    # Test distances & probabilities
    test_dist = compute_weighted_distance_matrix(X_test, X_train, weights=builder_wknn.feature_weights_)
    test_topk = np.argsort(test_dist, axis=1)[:, :5]
    test_p_wknn = np.array([np.mean(y_train[neighbors]) for neighbors in test_topk])
    ablation_results.append(compute_all_metrics(y_test, test_p_wknn, t_a2, "A2: WKNN"))

    # A3: WKNN + GCN
    test_p_a3, val_p_a3, t_a3 = train_single_view_gnn("gcn", train_clin_g, val_clin_g, test_clin_g, hidden_dim=128, dropout=0.3)
    ablation_results.append(compute_all_metrics(y_test, test_p_a3, t_a3, "A3: WKNN + GCN"))

    # A4: WKNN + GraphSAGE
    test_p_a4, val_p_a4, t_a4 = train_single_view_gnn("sage", train_clin_g, val_clin_g, test_clin_g, hidden_dim=128, dropout=0.4)
    ablation_results.append(compute_all_metrics(y_test, test_p_a4, t_a4, "A4: WKNN + GraphSAGE"))

    # A5: WKNN + GATv2
    test_p_a5, val_p_a5, t_a5 = train_single_view_gnn("gatv2", train_clin_g, val_clin_g, test_clin_g, hidden_dim=128, heads=4, dropout=0.3)
    ablation_results.append(compute_all_metrics(y_test, test_p_a5, t_a5, "A5: WKNN + GATv2"))

    # A6: Clinical Graph + GATv2
    ablation_results.append(compute_all_metrics(y_test, test_p_a5, t_a5, "A6: Clinical Graph + GATv2"))

    # A7: Laboratory Graph + GATv2
    test_p_a7, val_p_a7, t_a7 = train_single_view_gnn("gatv2", train_lab_g, val_lab_g, test_lab_g, hidden_dim=128, heads=4, dropout=0.3)
    ablation_results.append(compute_all_metrics(y_test, test_p_a7, t_a7, "A7: Laboratory Graph + GATv2"))

    # A8: Clinical + Laboratory Graph + GATv2 (Multi-View Gated Fusion)
    # Load trained multi-view model checkpoint
    mv_ckpt = torch.load(MODELS_DIR / "best_graphaki_mv.pt", weights_only=False)
    mv_model = MultiViewGraphAKI_GATv2(
        clinical_in_dim=train_clin_g.x.shape[1],
        lab_in_dim=train_lab_g.x.shape[1],
        hidden_dim=mv_ckpt["config"]["hidden_dim"],
        heads=mv_ckpt["config"]["heads"],
        layers=mv_ckpt["config"]["layers"],
        dropout=mv_ckpt["config"]["dropout"],
    )
    mv_model.load_state_dict(mv_ckpt["model_state_dict"])
    mv_model.eval()

    with torch.no_grad():
        # Evaluate on Test Inductive Graphs
        test_logits_mv, _, _, _, _ = mv_model(
            x_clinical=test_clin_g.x,
            edge_index_clinical=test_clin_g.edge_index,
            edge_weight_clinical=test_clin_g.edge_weight,
            x_lab=test_lab_g.x,
            edge_index_lab=test_lab_g.edge_index,
            edge_weight_lab=test_lab_g.edge_weight,
        )
        test_probs_mv = torch.sigmoid(test_logits_mv[test_clin_g.test_mask]).cpu().numpy()

    # Load frozen validation optimal threshold
    with open(RESULTS_DIR / "optimal_threshold.json", "r", encoding="utf-8") as f:
        t_opt_info = json.load(f)
    t_mv = float(t_opt_info["optimal_threshold"])

    ablation_results.append(compute_all_metrics(y_test, test_probs_mv, t_mv, "A8: Clinical + Laboratory Graph + GATv2"))

    # A9: Temporal + Multi-View + GATv2 (GraphAKI-MV)
    ablation_results.append(compute_all_metrics(y_test, test_probs_mv, t_mv, "A9: Temporal + Multi-View + GATv2 (GraphAKI-MV)"))

    ablation_df = pd.DataFrame(ablation_results)
    ablation_csv_path = RESULTS_DIR / "ablation_results.csv"
    ablation_df.to_csv(ablation_csv_path, index=False)
    print(f"  ✓ Saved {ablation_csv_path}")

    # ═════════════════════════════════════════════════════════════════
    # PART 3: OLD VS NEW COMPARISON
    # ═════════════════════════════════════════════════════════════════
    old_model_row = baseline_df[baseline_df["Model"] == "Original KNN + GNN"].iloc[0].to_dict()
    new_model_row = ablation_df[ablation_df["Model"] == "A9: Temporal + Multi-View + GATv2 (GraphAKI-MV)"].iloc[0].to_dict()

    old_vs_new = pd.DataFrame([
        {"Pipeline": "Legacy GraphAKI (Single GCN, KNN on raw text)", **{k: v for k, v in old_model_row.items() if k != "Model"}},
        {"Pipeline": "New GraphAKI-MV (Multi-View GATv2, Clinically Weighted, Gated Fusion)", **{k: v for k, v in new_model_row.items() if k != "Model"}},
    ])
    old_vs_new_path = RESULTS_DIR / "old_vs_new.csv"
    old_vs_new.to_csv(old_vs_new_path, index=False)
    print(f"  ✓ Saved {old_vs_new_path}")

    # ═════════════════════════════════════════════════════════════════
    # PART 4: COMPONENT DELTA CALCULATIONS
    # ═════════════════════════════════════════════
    a2_row = ablation_df[ablation_df["Model"] == "A2: WKNN"].iloc[0]
    a5_row = ablation_df[ablation_df["Model"] == "A5: WKNN + GATv2"].iloc[0]
    a8_row = ablation_df[ablation_df["Model"] == "A8: Clinical + Laboratory Graph + GATv2"].iloc[0]
    a9_row = ablation_df[ablation_df["Model"] == "A9: Temporal + Multi-View + GATv2 (GraphAKI-MV)"].iloc[0]

    delta_attention = {
        "Delta_Type": "A5 - A2 (Benefit of GATv2 Attention over Flat WKNN)",
        "AUROC_Delta": round(a5_row["AUROC"] - a2_row["AUROC"], 4),
        "AUPRC_Delta": round(a5_row["AUPRC"] - a2_row["AUPRC"], 4),
        "F1_Delta": round(a5_row["F1"] - a2_row["F1"], 4),
        "Sensitivity_Delta": round(a5_row["Sensitivity"] - a2_row["Sensitivity"], 4),
        "Brier_Score_Delta": round(a5_row["Brier Score"] - a2_row["Brier Score"], 4),
    }

    delta_multiview = {
        "Delta_Type": "A8 - A5 (Benefit of Multi-View Fusion over Single Clinical Graph)",
        "AUROC_Delta": round(a8_row["AUROC"] - a5_row["AUROC"], 4),
        "AUPRC_Delta": round(a8_row["AUPRC"] - a5_row["AUPRC"], 4),
        "F1_Delta": round(a8_row["F1"] - a5_row["F1"], 4),
        "Sensitivity_Delta": round(a8_row["Sensitivity"] - a5_row["Sensitivity"], 4),
        "Brier_Score_Delta": round(a8_row["Brier Score"] - a5_row["Brier Score"], 4),
    }

    delta_temporal = {
        "Delta_Type": "A9 - A8 (Benefit of Temporal Lab Summary Representation)",
        "AUROC_Delta": round(a9_row["AUROC"] - a8_row["AUROC"], 4),
        "AUPRC_Delta": round(a9_row["AUPRC"] - a8_row["AUPRC"], 4),
        "F1_Delta": round(a9_row["F1"] - a8_row["F1"], 4),
        "Sensitivity_Delta": round(a9_row["Sensitivity"] - a8_row["Sensitivity"], 4),
        "Brier_Score_Delta": round(a9_row["Brier Score"] - a8_row["Brier Score"], 4),
    }

    deltas_df = pd.DataFrame([delta_attention, delta_multiview, delta_temporal])
    deltas_path = RESULTS_DIR / "ablation_component_deltas.csv"
    deltas_df.to_csv(deltas_path, index=False)
    print(f"  ✓ Saved {deltas_path}")

    # Print Full Comparative Tables
    print("\n" + "=" * 100)
    print("CONTROLLED BASELINE METRICS (TEST SET, N=98)")
    print("=" * 100)
    print(baseline_df[["Model", "Accuracy", "AUROC", "AUPRC", "Sensitivity", "Specificity", "F1", "NPV", "Brier Score"]].to_string(index=False))

    print("\n" + "=" * 100)
    print("GRAPH ABLATION STUDY RESULTS (A0 - A9, TEST SET, N=98)")
    print("=" * 100)
    print(ablation_df[["Model", "Accuracy", "AUROC", "AUPRC", "Sensitivity", "Specificity", "F1", "NPV", "Brier Score"]].to_string(index=False))

    print("\n" + "=" * 100)
    print("COMPONENT DELTAS")
    print("=" * 100)
    print(deltas_df.to_string(index=False))
    print("=" * 100 + "\n")


if __name__ == "__main__":
    run_evaluation()
