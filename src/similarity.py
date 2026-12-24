"""
GraphAKI Patient Similarity and Clinically Weighted KNN Graph Construction.

Implements:
  1. Distance metrics:
     - Standard Euclidean distance
     - Cosine similarity / distance
     - Clinically Weighted Euclidean distance (feature groups: renal, hemodynamic, metabolic, surgical, demographic)
     - Adaptive Bandwidth KNN
  2. Weighting strategies:
     - 'equal': all feature weights = 1.0
     - 'clinical_prior': clinically documented domain weights
     - 'learned_train': train-only feature importance weights (never using val/test labels)
  3. Inductive leakage-safe KNN graph construction:
     - Train: train -> train
     - Validation: validation -> train
     - Test: test -> train
     - Strictly no test->test, val->val, or test->val edges.
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch


# Clinically Defined Feature Group Mappings
FEATURE_GROUPS: Dict[str, List[str]] = {
    "renal": [
        "baseline_creatinine",
        "baseline_bun",
        "ckd",
    ],
    "hemodynamic": [
        "systolic_bp",
        "diastolic_bp",
        "map",
        "heart_rate",
        "cardiovascular_disease",
        "cad",
        "chf",
        "atrial_fib",
    ],
    "metabolic": [
        "bmi",
        "baseline_sodium",
        "baseline_potassium",
        "diabetes",
        "obesity",
        "liver_disease",
    ],
    "surgical": [
        "is_emergency",
        "is_surgical_service",
        "has_procedure",
        "has_allergy",
        "service_CARDIOTHORACIC",
        "service_MEDICINE",
        "service_NEUROLOGY",
        "service_NEUROSURGERY",
        "service_OBSTETRICS",
        "service_ORTHOPAEDICS",
        "service_OTHER",
        "service_PLASTIC",
        "service_PSYCHIATRY",
        "service_SURGERY",
        "service_UROLOGY",
        "surgery_category_abdominal_general",
        "surgery_category_cardiac_vascular",
        "surgery_category_invasive_bedside",
        "surgery_category_neurosurgical",
        "surgery_category_none",
        "surgery_category_orthopaedic",
        "surgery_category_other_surgical",
        "cancer",
        "copd",
    ],
    "demographic": [
        "sex_F",
        "sex_M",
    ],
}

# Documented Clinical Prior Weights
CLINICAL_GROUP_PRIORS: Dict[str, float] = {
    "renal": 3.0,          # Direct indicators of pre-existing nephropathy and baseline renal reserve
    "hemodynamic": 2.2,    # Perfusion pressure, cardiac output, and vascular autoregulation
    "surgical": 1.8,       # Operative insult, surgical invasiveness, and emergency urgency
    "metabolic": 1.4,      # Electrolyte disturbances, acid-base, diabetes, and volume status
    "demographic": 1.0,    # Baseline demographic context
}


def compute_feature_weights(
    feature_names: List[str],
    weighting_strategy: Literal["equal", "clinical_prior", "learned_train"] = "clinical_prior",
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    random_state: int = 42,
) -> np.ndarray:
    """Compute per-feature weights for Clinically Weighted KNN.

    Args:
        feature_names: List of feature column names.
        weighting_strategy: 'equal', 'clinical_prior', or 'learned_train'.
        X_train: Training feature matrix (only required if weighting_strategy='learned_train').
        y_train: Training labels (only required if weighting_strategy='learned_train').
        random_state: Random state for reproducible training-only feature importance.

    Returns:
        weights: 1D numpy array of shape [num_features] with non-negative weights.
    """
    n_features = len(feature_names)
    weights = np.ones(n_features, dtype=np.float32)

    if weighting_strategy == "equal":
        return weights

    elif weighting_strategy == "clinical_prior":
        for i, fname in enumerate(feature_names):
            matched = False
            for group, group_features in FEATURE_GROUPS.items():
                if fname in group_features:
                    weights[i] = CLINICAL_GROUP_PRIORS.get(group, 1.0)
                    matched = True
                    break
            if not matched:
                weights[i] = 1.0
        # Normalize so mean weight is 1.0
        weights = weights / np.mean(weights)
        return weights.astype(np.float32)

    elif weighting_strategy == "learned_train":
        if X_train is None or y_train is None:
            raise ValueError("X_train and y_train are required for 'learned_train' weighting.")
        from sklearn.ensemble import RandomForestClassifier

        # Fit Random Forest feature importances on TRAIN only
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )
        rf.fit(X_train, y_train)
        importances = rf.feature_importances_
        # Combine learned importance with baseline offset to prevent zero-weighting
        weights = importances + 0.05
        weights = weights / np.mean(weights)
        return weights.astype(np.float32)

    else:
        raise ValueError(f"Unknown weighting strategy: {weighting_strategy}")


def _pairwise_euclidean(X_query: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
    """Compute exact pairwise Euclidean distances in NumPy without importing scikit-learn."""
    A = np.asarray(X_query, dtype=np.float64)
    B = np.asarray(X_ref, dtype=np.float64)
    a_sq = np.einsum("ij,ij->i", A, A)[:, None]
    b_sq = np.einsum("ij,ij->i", B, B)[None, :]
    d2 = a_sq + b_sq - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    np.sqrt(d2, out=d2)
    return d2.astype(np.float32)


def _pairwise_cosine_distance(X_query: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine distances (1 - cosine_similarity) in NumPy."""
    A = np.asarray(X_query, dtype=np.float64)
    B = np.asarray(X_ref, dtype=np.float64)
    a_norm = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    b_norm = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    sim = (A / a_norm) @ (B / b_norm).T
    return np.maximum(0.0, 1.0 - sim).astype(np.float32)


def compute_weighted_distance_matrix(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    weights: Optional[np.ndarray] = None,
    metric: Literal["weighted_euclidean", "euclidean", "cosine"] = "weighted_euclidean",
) -> np.ndarray:
    """Compute pairwise distance matrix between query and reference sets.

    Args:
        X_query: Query points of shape [N_query, D].
        X_ref: Reference points of shape [N_ref, D].
        weights: Feature weights of shape [D].
        metric: 'weighted_euclidean', 'euclidean', or 'cosine'.

    Returns:
        dist_matrix: Array of shape [N_query, N_ref].
    """
    if metric == "euclidean":
        return _pairwise_euclidean(X_query, X_ref)

    elif metric == "cosine":
        return _pairwise_cosine_distance(X_query, X_ref)

    elif metric == "weighted_euclidean":
        if weights is None:
            weights = np.ones(X_query.shape[1], dtype=np.float32)
        sqrt_w = np.sqrt(weights)
        X_q_w = X_query * sqrt_w
        X_r_w = X_ref * sqrt_w
        return _pairwise_euclidean(X_q_w, X_r_w)

    else:
        raise ValueError(f"Unknown distance metric: {metric}")


def distance_to_similarity_weight(
    distances: np.ndarray,
    method: Literal["inverse", "gaussian_adaptive"] = "inverse",
    bandwidth: Optional[float] = None,
) -> np.ndarray:
    """Convert distance values into positive edge weights in (0, 1].

    Args:
        distances: Array of non-negative distance values.
        method: 'inverse' (w = 1 / (1 + d)) or 'gaussian_adaptive' (w = exp(-d^2 / 2*sigma^2)).
        bandwidth: Adaptive bandwidth sigma for Gaussian kernel.

    Returns:
        weights: Array of similarity weights of the same shape.
    """
    if method == "inverse":
        return 1.0 / (1.0 + distances)
    elif method == "gaussian_adaptive":
        sigma = bandwidth if bandwidth is not None and bandwidth > 0 else 1.0
        return np.exp(- (distances ** 2) / (2.0 * (sigma ** 2) + 1e-8))
    else:
        raise ValueError(f"Unknown similarity conversion method: {method}")


class InductiveKNNGraphBuilder:
    """Constructs leakage-safe KNN patient-similarity graphs.

    Enforces inductive constraints:
      - Train graph: train nodes connect to top-k train neighbors.
      - Validation graph: validation nodes connect to top-k train reference nodes.
      - Test graph: test nodes connect to top-k train reference nodes.
    """

    def __init__(
        self,
        k: int = 5,
        metric: Literal["weighted_euclidean", "euclidean", "cosine"] = "weighted_euclidean",
        weighting_strategy: Literal["equal", "clinical_prior", "learned_train"] = "clinical_prior",
        similarity_method: Literal["inverse", "gaussian_adaptive"] = "inverse",
        feature_names: Optional[List[str]] = None,
    ) -> None:
        if k not in [3, 5, 10]:
            print(f"  Note: k={k} selected (standard options: k=3, k=5, k=10; default: 5).")
        self.k = k
        self.metric = metric
        self.weighting_strategy = weighting_strategy
        self.similarity_method = similarity_method
        self.feature_names = feature_names

        self.feature_weights_: Optional[np.ndarray] = None
        self.train_X_ref_: Optional[np.ndarray] = None
        self.adaptive_sigma_: float = 1.0
        self.is_fitted_ = False

    def fit_train(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fit similarity model on training features and construct the training graph.

        Args:
            X_train: Training feature matrix [N_train, D].
            y_train: Training labels [N_train] (used only if weighting_strategy='learned_train').

        Returns:
            edge_index: Tensor of shape [2, E_train].
            edge_weight: Tensor of shape [E_train].
        """
        N_train, D = X_train.shape
        self.train_X_ref_ = X_train.copy()

        # Compute feature weights
        fnames = self.feature_names if self.feature_names is not None else [f"f_{i}" for i in range(D)]
        self.feature_weights_ = compute_feature_weights(
            feature_names=fnames,
            weighting_strategy=self.weighting_strategy,
            X_train=X_train,
            y_train=y_train,
        )

        # Compute pairwise distances in row chunks to avoid allocating an N_train x N_train matrix
        k_val = min(self.k, N_train - 1)
        chunk_size = 256
        kth_dists_list: List[np.ndarray] = []
        top_neighbors: List[Tuple[np.ndarray, np.ndarray]] = [None] * N_train  # type: ignore[list-item]

        if self.metric == "weighted_euclidean":
            sqrt_w = np.sqrt(self.feature_weights_)
            X_ref_scaled = X_train * sqrt_w
        else:
            X_ref_scaled = X_train

        for start in range(0, N_train, chunk_size):
            end = min(start + chunk_size, N_train)
            if self.metric == "euclidean":
                chunk_dists = _pairwise_euclidean(X_train[start:end], X_train)
            elif self.metric == "cosine":
                chunk_dists = _pairwise_cosine_distance(X_train[start:end], X_train)
            elif self.metric == "weighted_euclidean":
                chunk_dists = _pairwise_euclidean(X_ref_scaled[start:end], X_ref_scaled)
            else:
                raise ValueError(f"Unknown distance metric: {self.metric}")

            # Exclude self-loops
            for r in range(end - start):
                chunk_dists[r, start + r] = np.inf

            # Track k-th nearest distance for adaptive bandwidth using O(N) partition
            kth_chunk = np.partition(chunk_dists, k_val - 1, axis=1)[:, k_val - 1]
            kth_dists_list.append(kth_chunk)

            # Extract top-k neighbors per node
            for r in range(end - start):
                u = start + r
                row = chunk_dists[r]
                neighbor_indices = np.argsort(row)[:k_val]
                top_neighbors[u] = (neighbor_indices, row[neighbor_indices].copy())

        kth_dists = np.concatenate(kth_dists_list) if kth_dists_list else np.array([1.0])
        finite_kth = kth_dists[np.isfinite(kth_dists)]
        self.adaptive_sigma_ = float(np.mean(finite_kth)) if len(finite_kth) > 0 else 1.0

        # Build training edges (top-k neighbors per node)
        edge_dict: Dict[Tuple[int, int], float] = {}

        for u, (neighbor_indices, neighbor_dists) in enumerate(top_neighbors):
            for v, d in zip(neighbor_indices, neighbor_dists):
                w = float(distance_to_similarity_weight(
                    d, method=self.similarity_method, bandwidth=self.adaptive_sigma_
                ))
                # Add bidirectional connections with max-weight deduplication
                for src, dst in [(u, int(v)), (int(v), u)]:
                    if (src, dst) in edge_dict:
                        edge_dict[(src, dst)] = max(edge_dict[(src, dst)], w)
                    else:
                        edge_dict[(src, dst)] = w

        n_edges = len(edge_dict)
        edges_np = np.empty((2, n_edges), dtype=np.int64)
        weights_np = np.empty(n_edges, dtype=np.float32)
        for idx, ((src, dst), w) in enumerate(edge_dict.items()):
            edges_np[0, idx] = src
            edges_np[1, idx] = dst
            weights_np[idx] = w

        edge_index = torch.from_numpy(edges_np)
        edge_weight = torch.from_numpy(weights_np)

        self.is_fitted_ = True
        return edge_index, edge_weight

    def build_query_graph(
        self,
        X_query: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct inductive edges connecting unseen query nodes to training reference nodes.

        Query nodes (validation or test) connect ONLY to training reference nodes.
        Strictly prevents query-to-query connections.

        Args:
            X_query: Unseen node feature matrix [N_query, D].

        Returns:
            edge_index: Tensor of shape [2, E_query] where edge_index[0] in [0, N_query-1]
                        and edge_index[1] in [0, N_train-1] (or offset accordingly).
            edge_weight: Tensor of shape [E_query].
        """
        if not self.is_fitted_ or self.train_X_ref_ is None:
            raise RuntimeError("InductiveKNNGraphBuilder must be fitted on train set first.")

        N_query = X_query.shape[0]
        N_train = self.train_X_ref_.shape[0]
        k_val = min(self.k, N_train)

        # Distances from query nodes to training reference nodes: [N_query, N_train]
        dist_matrix = compute_weighted_distance_matrix(
            X_query, self.train_X_ref_, weights=self.feature_weights_, metric=self.metric
        )

        src_nodes = []
        dst_nodes = []
        weights = []

        for u in range(N_query):
            neighbor_indices = np.argsort(dist_matrix[u])[:k_val]
            for v in neighbor_indices:
                d = dist_matrix[u, v]
                w = float(distance_to_similarity_weight(
                    d, method=self.similarity_method, bandwidth=self.adaptive_sigma_
                ))
                src_nodes.append(u)
                dst_nodes.append(int(v))
                weights.append(w)

        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        return edge_index, edge_weight


if __name__ == "__main__":
    X_tr = np.random.randn(100, 45).astype(np.float32)
    y_tr = np.random.randint(0, 2, size=100)
    X_val = np.random.randn(20, 45).astype(np.float32)

    builder = InductiveKNNGraphBuilder(k=5, weighting_strategy="clinical_prior")
    ei_train, ew_train = builder.fit_train(X_tr, y_tr)
    ei_val, ew_val = builder.build_query_graph(X_val)

    print(f"Train graph edges: {ei_train.shape[1]} edges")
    print(f"Val inductive query edges: {ei_val.shape[1]} edges (Expected: {20 * 5})")
