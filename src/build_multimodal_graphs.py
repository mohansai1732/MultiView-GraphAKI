"""
GraphAKI Multimodal and Inductive Graph Construction Pipeline.

Builds:
  1. Clinical Graph View (from preprocessed clinical features with Clinically Weighted KNN)
  2. Laboratory Graph View (from pre-t0 laboratory feature representations)
  3. Inductive leakage-safe PyTorch Geometric Data objects:
     - train_clinical_graph.pt, validation_clinical_graph.pt, test_clinical_graph.pt
     - train_lab_graph.pt, validation_lab_graph.pt, test_lab_graph.pt
  4. Graph statistics (nodes, edges, degree distribution, connected components, homophily, etc.)
  5. Publication-quality NetworkX / Matplotlib graph visualizations.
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
import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.similarity import (
    CLINICAL_GROUP_PRIORS,
    FEATURE_GROUPS,
    InductiveKNNGraphBuilder,
    compute_feature_weights,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


# ═════════════════════════════════════════════════════════════════════
# 1. GRAPH STATISTICS CALCULATION
# ═════════════════════════════════════════════════════════════════════

def compute_graph_statistics(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    y: torch.Tensor,
    num_nodes: int,
    graph_name: str = "clinical_train",
) -> Dict[str, Any]:
    """Compute comprehensive topological and homophily statistics for a graph.

    Args:
        edge_index: Tensor of shape [2, E].
        edge_weight: Tensor of shape [E].
        y: Node labels of shape [N].
        num_nodes: Total number of nodes in graph.
        graph_name: Descriptive name for reporting.

    Returns:
        Dict containing graph metrics.
    """
    E = edge_index.shape[1]
    N = num_nodes

    # Convert to NetworkX graph for component analysis
    G = nx.Graph()
    G.add_nodes_from(range(N))

    src_list = edge_index[0].cpu().numpy().tolist()
    dst_list = edge_index[1].cpu().numpy().tolist()
    weight_list = edge_weight.cpu().numpy().tolist()

    for u, v, w in zip(src_list, dst_list, weight_list):
        if u != v:  # exclude self-loops in nx
            G.add_edge(u, v, weight=w)

    # Degrees
    degrees = np.array([d for _, d in G.degree()])
    isolated_nodes = int(np.sum(degrees == 0))
    avg_degree = float(np.mean(degrees)) if N > 0 else 0.0

    degree_dist = {
        "min": int(np.min(degrees)) if N > 0 else 0,
        "max": int(np.max(degrees)) if N > 0 else 0,
        "median": float(np.median(degrees)) if N > 0 else 0.0,
        "mean": round(avg_degree, 2),
        "std": round(float(np.std(degrees)), 2) if N > 0 else 0.0,
    }

    # Connected components
    n_components = nx.number_connected_components(G)
    largest_cc_size = len(max(nx.connected_components(G), key=len)) if N > 0 else 0

    # Edge weight statistics
    weights_np = edge_weight.cpu().numpy()
    weight_dist = {
        "min": round(float(np.min(weights_np)), 4) if E > 0 else 0.0,
        "max": round(float(np.max(weights_np)), 4) if E > 0 else 0.0,
        "mean": round(float(np.mean(weights_np)), 4) if E > 0 else 0.0,
        "std": round(float(np.std(weights_np)), 4) if E > 0 else 0.0,
    }

    # Homophily ratio: fraction of edges connecting same-class nodes
    y_np = y.cpu().numpy()
    if E > 0:
        src_y = y_np[edge_index[0].cpu().numpy()]
        dst_y = y_np[edge_index[1].cpu().numpy()]
        same_class_edges = np.sum(src_y == dst_y)
        homophily_ratio = float(same_class_edges / E)
    else:
        homophily_ratio = 0.0

    # AKI prevalence
    aki_pos = int(np.sum(y_np == 1))
    aki_prev = round(float(aki_pos / N * 100), 2) if N > 0 else 0.0

    return {
        "graph_name": graph_name,
        "nodes": N,
        "edges": E,
        "average_degree": round(avg_degree, 2),
        "degree_distribution": degree_dist,
        "connected_components": n_components,
        "largest_connected_component_size": largest_cc_size,
        "isolated_nodes": isolated_nodes,
        "edge_weight_distribution": weight_dist,
        "edge_homophily_ratio": round(homophily_ratio, 4),
        "aki_positive_count": aki_pos,
        "aki_prevalence_pct": aki_prev,
    }


# ═════════════════════════════════════════════════════════════════════
# 2. INDUCTIVE PYG GRAPH BUILDER
# ═════════════════════════════════════════════════════════════════════

def build_split_graphs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_pids: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_pids: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_pids: np.ndarray,
    feature_names: List[str],
    k: int = 5,
    view_name: str = "clinical",
    weighting_strategy: str = "clinical_prior",
) -> Tuple[Data, Data, Data, Dict[str, Any]]:
    """Build train, validation, and test PyG Data objects under strict inductive rules.

    Train Graph:
      - x: [N_train, D]
      - edge_index: train <-> train edges [2, E_train]
      - edge_weight: [E_train]

    Validation Graph (Inductive):
      - x: [N_train + N_val, D]
      - edges: train <-> train AND val <-> train query edges (NO val <-> val edges!)
      - train_mask, val_mask

    Test Graph (Inductive):
      - x: [N_train + N_test, D]
      - edges: train <-> train AND test <-> train query edges (NO test <-> test edges!)
      - train_mask, test_mask
    """
    print(f"\n--- Building {view_name.upper()} Graph View (k={k}, weighting={weighting_strategy}) ---")

    builder = InductiveKNNGraphBuilder(
        k=k,
        metric="weighted_euclidean",
        weighting_strategy=weighting_strategy,
        similarity_method="inverse",
        feature_names=feature_names,
    )

    # 1. Fit on TRAIN and build train graph
    train_edge_index, train_edge_weight = builder.fit_train(X_train, y_train)
    N_train = len(X_train)

    train_data = Data(
        x=torch.tensor(X_train, dtype=torch.float32),
        edge_index=train_edge_index,
        edge_weight=train_edge_weight,
        y=torch.tensor(y_train, dtype=torch.long),
        patient_id=torch.tensor(train_pids, dtype=torch.long),
        train_mask=torch.ones(N_train, dtype=torch.bool),
    )
    print(f"  ✓ {view_name.capitalize()} Train Graph: {N_train} nodes, {train_edge_index.shape[1]} edges.")

    # 2. Build VALIDATION Inductive Graph (Validation nodes connect to Train reference nodes only)
    val_query_edges, val_query_weights = builder.build_query_graph(X_val)
    N_val = len(X_val)

    # Validation node indices offset by N_train
    val_src = val_query_edges[0] + N_train  # [N_train .. N_train + N_val - 1]
    val_dst = val_query_edges[1]            # [0 .. N_train - 1]

    # Add bidirectional query connections: (val -> train) and (train -> val)
    val_inductive_src = torch.cat([val_src, val_dst])
    val_inductive_dst = torch.cat([val_dst, val_src])
    val_inductive_weights = torch.cat([val_query_weights, val_query_weights])
    val_inductive_edges = torch.stack([val_inductive_src, val_inductive_dst], dim=0)

    # Combine with base train graph for full inductive message passing
    full_val_edge_index = torch.cat([train_edge_index, val_inductive_edges], dim=1)
    full_val_edge_weight = torch.cat([train_edge_weight, val_inductive_weights])

    combined_val_x = np.vstack([X_train, X_val])
    combined_val_y = np.concatenate([y_train, y_val])
    combined_val_pids = np.concatenate([train_pids, val_pids])

    val_mask = torch.zeros(N_train + N_val, dtype=torch.bool)
    val_mask[N_train:] = True
    train_mask_val = torch.zeros(N_train + N_val, dtype=torch.bool)
    train_mask_val[:N_train] = True

    val_data = Data(
        x=torch.tensor(combined_val_x, dtype=torch.float32),
        edge_index=full_val_edge_index,
        edge_weight=full_val_edge_weight,
        y=torch.tensor(combined_val_y, dtype=torch.long),
        patient_id=torch.tensor(combined_val_pids, dtype=torch.long),
        train_mask=train_mask_val,
        val_mask=val_mask,
    )
    print(f"  ✓ {view_name.capitalize()} Validation Inductive Graph: {N_train + N_val} nodes, {full_val_edge_index.shape[1]} edges.")

    # 3. Build TEST Inductive Graph (Test nodes connect to Train reference nodes only)
    test_query_edges, test_query_weights = builder.build_query_graph(X_test)
    N_test = len(X_test)

    test_src = test_query_edges[0] + N_train
    test_dst = test_query_edges[1]

    test_inductive_src = torch.cat([test_src, test_dst])
    test_inductive_dst = torch.cat([test_dst, test_src])
    test_inductive_weights = torch.cat([test_query_weights, test_query_weights])
    test_inductive_edges = torch.stack([test_inductive_src, test_inductive_dst], dim=0)

    full_test_edge_index = torch.cat([train_edge_index, test_inductive_edges], dim=1)
    full_test_edge_weight = torch.cat([train_edge_weight, test_inductive_weights])

    combined_test_x = np.vstack([X_train, X_test])
    combined_test_y = np.concatenate([y_train, y_test])
    combined_test_pids = np.concatenate([train_pids, test_pids])

    test_mask = torch.zeros(N_train + N_test, dtype=torch.bool)
    test_mask[N_train:] = True
    train_mask_test = torch.zeros(N_train + N_test, dtype=torch.bool)
    train_mask_test[:N_train] = True

    test_data = Data(
        x=torch.tensor(combined_test_x, dtype=torch.float32),
        edge_index=full_test_edge_index,
        edge_weight=full_test_edge_weight,
        y=torch.tensor(combined_test_y, dtype=torch.long),
        patient_id=torch.tensor(combined_test_pids, dtype=torch.long),
        train_mask=train_mask_test,
        test_mask=test_mask,
    )
    print(f"  ✓ {view_name.capitalize()} Test Inductive Graph: {N_train + N_test} nodes, {full_test_edge_index.shape[1]} edges.")

    # Calculate statistics for the training graph
    stats = compute_graph_statistics(
        edge_index=train_edge_index,
        edge_weight=train_edge_weight,
        y=torch.tensor(y_train),
        num_nodes=N_train,
        graph_name=f"{view_name}_train",
    )

    return train_data, val_data, test_data, stats


# ═════════════════════════════════════════════════════════════════════
# 3. GRAPH VISUALIZATION
# ═════════════════════════════════════════════════════════════════════

def plot_graph_visualization(
    data: Data,
    output_path: Path,
    title: str = "GraphAKI Patient Similarity Graph",
    max_nodes_to_plot: int = 150,
) -> Path:
    """Generate high-quality graph visualization using NetworkX and Matplotlib."""
    G = nx.Graph()

    N = min(data.x.shape[0], max_nodes_to_plot)
    G.add_nodes_from(range(N))

    src_list = data.edge_index[0].cpu().numpy()
    dst_list = data.edge_index[1].cpu().numpy()
    w_list = data.edge_weight.cpu().numpy()

    for u, v, w in zip(src_list, dst_list, w_list):
        if u < N and v < N and u != v:
            G.add_edge(int(u), int(v), weight=float(w))

    y_sub = data.y[:N].cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 8), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFBFC")

    pos = nx.spring_layout(G, k=0.25, iterations=50, seed=42)

    # Colors by class
    node_colors = ["#E74C3C" if y == 1 else "#2980B9" for y in y_sub]
    node_sizes = [70 if y == 1 else 35 for y in y_sub]

    # Draw edges with transparency based on weight
    edges = G.edges(data=True)
    weights = [e[2]["weight"] for e in edges]
    if weights:
        w_norm = [(w - min(weights)) / (max(weights) - min(weights) + 1e-5) * 1.5 + 0.3 for w in weights]
    else:
        w_norm = [0.5 for _ in edges]

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, width=w_norm, edge_color="#7F8C8D")
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="white", linewidths=0.8
    )

    # Legend
    ax.scatter([], [], color="#E74C3C", s=80, label=f"AKI Positive (y=1)")
    ax.scatter([], [], color="#2980B9", s=40, label=f"Non-AKI (y=0)")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=10)

    ax.set_title(f"{title}\n({N} sampled patient nodes, {len(edges)} similarity edges)", fontsize=13, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved visualization: {output_path}")
    return output_path


# ═════════════════════════════════════════════════════════════════════
# 4. MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("GraphAKI Multimodal & Inductive Graph Construction")
    print("=" * 70)

    # 1. Load preprocessed splits
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    feature_cols = [c for c in train_df.columns if c not in ["patient_id", "aki_label"]]

    # 2. Extract Laboratory View Feature Subset (Renal, Metabolic, Vitals)
    lab_feature_cols = [
        c for c in feature_cols if any(k in c.lower() for k in [
            "creatinine", "bun", "sodium", "potassium", "hemoglobin",
            "systolic_bp", "diastolic_bp", "map", "heart_rate", "bmi",
            "platelets", "glucose", "albumin", "ast", "alt"
        ])
    ]
    clin_feature_cols = [c for c in feature_cols if c not in lab_feature_cols]
    
    print(f"Extracted {len(clin_feature_cols)} features for Clinical Graph View: {clin_feature_cols}")
    print(f"Extracted {len(lab_feature_cols)} features for Laboratory Graph View: {lab_feature_cols}")

    X_train_clin = train_df[clin_feature_cols].values.astype(np.float32)
    y_train = train_df["aki_label"].values.astype(np.int64)
    train_pids = train_df["patient_id"].values.astype(np.int64)

    X_val_clin = val_df[clin_feature_cols].values.astype(np.float32)
    y_val = val_df["aki_label"].values.astype(np.int64)
    val_pids = val_df["patient_id"].values.astype(np.int64)

    X_test_clin = test_df[clin_feature_cols].values.astype(np.float32)
    y_test = test_df["aki_label"].values.astype(np.int64)
    test_pids = test_df["patient_id"].values.astype(np.int64)

    print(f"Loaded patient data:")
    print(f"  Train: {len(train_df)} patients, {len(feature_cols)} clinical features.")
    print(f"  Val:   {len(val_df)} patients.")
    print(f"  Test:  {len(test_df)} patients.")

    X_train_lab = train_df[lab_feature_cols].values.astype(np.float32)
    X_val_lab = val_df[lab_feature_cols].values.astype(np.float32)
    X_test_lab = test_df[lab_feature_cols].values.astype(np.float32)

    # 3. Build Clinical Graph View (k=5 default)
    train_clin_g, val_clin_g, test_clin_g, clin_stats = build_split_graphs(
        X_train=X_train_clin,
        y_train=y_train,
        train_pids=train_pids,
        X_val=X_val_clin,
        y_val=y_val,
        val_pids=val_pids,
        X_test=X_test_clin,
        y_test=y_test,
        test_pids=test_pids,
        feature_names=clin_feature_cols,
        k=5,
        view_name="clinical",
        weighting_strategy="clinical_prior",
    )

    # 4. Build Laboratory Graph View (k=5 default)
    train_lab_g, val_lab_g, test_lab_g, lab_stats = build_split_graphs(
        X_train=X_train_lab,
        y_train=y_train,
        train_pids=train_pids,
        X_val=X_val_lab,
        y_val=y_val,
        val_pids=val_pids,
        X_test=X_test_lab,
        y_test=y_test,
        test_pids=test_pids,
        feature_names=lab_feature_cols,
        k=5,
        view_name="laboratory",
        weighting_strategy="clinical_prior",
    )

    # 5. Save PyG Graph Objects
    print("\n--- Saving PyTorch Geometric Graph Artifacts ---")
    torch.save(train_clin_g, PROCESSED_DIR / "train_clinical_graph.pt")
    torch.save(val_clin_g, PROCESSED_DIR / "validation_clinical_graph.pt")
    torch.save(test_clin_g, PROCESSED_DIR / "test_clinical_graph.pt")

    torch.save(train_lab_g, PROCESSED_DIR / "train_lab_graph.pt")
    torch.save(val_lab_g, PROCESSED_DIR / "validation_lab_graph.pt")
    torch.save(test_lab_g, PROCESSED_DIR / "test_lab_graph.pt")
    print(f"  ✓ Saved 6 PyG graph tensors to data/processed/*.pt")

    # 6. Save Graph Metadata & Statistics
    graph_metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "graph_views": ["clinical", "laboratory"],
        "default_k": 5,
        "supported_k_values": [3, 5, 10],
        "distance_metric": "weighted_euclidean",
        "weighting_strategy": "clinical_prior",
        "clinical_group_weights": CLINICAL_GROUP_PRIORS,
        "feature_group_definitions": FEATURE_GROUPS,
        "inductive_leakage_safe_rules": [
            "Train: train <-> train edges only",
            "Validation: val <-> train reference edges only (no val <-> val)",
            "Test: test <-> train reference edges only (no test <-> test)",
        ],
        "node_counts": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "total_eligible_patients": len(train_df) + len(val_df) + len(test_df),
        },
        "feature_dimensions": {
            "clinical_view": len(feature_cols),
            "laboratory_view": len(lab_feature_cols),
        },
    }
    (PROCESSED_DIR / "graph_metadata.json").write_text(
        json.dumps(graph_metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"  ✓ Saved data/processed/graph_metadata.json")

    all_stats = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "clinical_view_training_graph": clin_stats,
        "laboratory_view_training_graph": lab_stats,
    }
    (RESULTS_DIR / "graph_statistics.json").write_text(
        json.dumps(all_stats, indent=2) + "\n", encoding="utf-8"
    )
    print(f"  ✓ Saved results/graph_statistics.json")

    # 7. Generate Visualizations
    print("\n--- Generating Graph Visualizations ---")
    plot_graph_visualization(
        train_clin_g,
        PLOTS_DIR / "clinical_graph_visualization.png",
        title="GraphAKI Clinical Patient-Similarity Graph (Training Split)",
    )
    plot_graph_visualization(
        train_lab_g,
        PLOTS_DIR / "lab_graph_visualization.png",
        title="GraphAKI Laboratory Patient-Similarity Graph (Training Split)",
    )

    print("\n=======================================================")
    print("GRAPH CONSTRUCTION & STATISTICS SUMMARY")
    print("=======================================================")
    print(f"Clinical Graph (Train): {clin_stats['nodes']} nodes, {clin_stats['edges']} edges, avg degree: {clin_stats['average_degree']}, homophily: {clin_stats['edge_homophily_ratio']}")
    print(f"Laboratory Graph (Train): {lab_stats['nodes']} nodes, {lab_stats['edges']} edges, avg degree: {lab_stats['average_degree']}, homophily: {lab_stats['edge_homophily_ratio']}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
