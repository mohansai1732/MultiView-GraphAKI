import csv
import gc
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from src.gnn_models import MultiViewGraphAKI_GATv2
from src.similarity import InductiveKNNGraphBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


class InferenceEngine:
    def __init__(self):
        # 1. Load Preprocessing Parameters (pure JSON avoids scikit-learn/scipy RAM overhead)
        params_path = MODELS_DIR / "preprocessor_params.json"
        if params_path.exists():
            with open(params_path, "r", encoding="utf-8") as f:
                params = json.load(f)
            self._valid_cols = params["valid_numerical_cols"]
            self._medians = np.asarray(params["imputer_medians"], dtype=np.float64)
            self._means = np.asarray(params["scaler_mean"], dtype=np.float64)
            self._scales = np.asarray(params["scaler_scale"], dtype=np.float64)
            self._support_idx = np.asarray(params["support_indices"], dtype=np.int64)
            self.scaler = None
        else:
            import __main__
            import joblib
            from src.feature_engineering_pipeline import ClinicalDataPreprocessor

            __main__.ClinicalDataPreprocessor = ClinicalDataPreprocessor
            self.scaler = joblib.load(MODELS_DIR / "clinical_preprocessor.pkl")
            self._valid_cols = list(self.scaler.valid_numerical_cols_)

        with open(MODELS_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
            feat_cols = json.load(f)
            self.all_cols = feat_cols["clinical_features"]  # This array has both clin and lab from old naming
            self.lab_cols = [
                "creatinine", "hemoglobin", "platelets", "sodium", "potassium",
                "glucose", "bun", "albumin", "ast", "alt",
            ]
            self.clin_cols = [c for c in self.all_cols if c not in self.lab_cols]
            self._clin_indices = [self.all_cols.index(c) for c in self.clin_cols]
            self._lab_indices = [self.all_cols.index(c) for c in self.lab_cols]

        # 2. Load Train Dataset (Anchor Graph) via csv module to avoid pandas memory overhead
        clin_rows = []
        lab_rows = []
        y_rows = []
        with open(PROCESSED_DIR / "train.csv", "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clin_rows.append([float(row[c]) for c in self.clin_cols])
                lab_rows.append([float(row[c]) for c in self.lab_cols])
                y_rows.append(int(float(row["aki_label"])))

        X_train_clin = np.asarray(clin_rows, dtype=np.float32)
        X_train_lab = np.asarray(lab_rows, dtype=np.float32)
        y_train = np.asarray(y_rows, dtype=np.int64)
        del clin_rows, lab_rows, y_rows

        # 3. Fit Inductive Graph Builders
        self.builder_clin = InductiveKNNGraphBuilder(
            k=5, weighting_strategy="clinical_prior", feature_names=self.clin_cols
        )
        self.train_edge_index_clin, self.train_edge_weight_clin = self.builder_clin.fit_train(
            X_train_clin, y_train
        )

        self.builder_lab = InductiveKNNGraphBuilder(
            k=5, weighting_strategy="clinical_prior", feature_names=self.lab_cols
        )
        self.train_edge_index_lab, self.train_edge_weight_lab = self.builder_lab.fit_train(
            X_train_lab, y_train
        )

        # 4. Load Neural Network
        self.device = torch.device("cpu")
        checkpoint = torch.load(
            MODELS_DIR / "best_graphaki_mv.pt", map_location=self.device, weights_only=True
        )

        config = checkpoint.get("config", {})
        hidden_dim = config.get("hidden_dim", 64)
        heads = config.get("heads", 4)
        layers = config.get("layers", 2)
        dropout = config.get("dropout", 0.0)

        self.model = MultiViewGraphAKI_GATv2(
            clinical_in_dim=len(self.clin_cols),
            lab_in_dim=len(self.lab_cols),
            hidden_dim=hidden_dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.N_train = X_train_clin.shape[0]

        # Pre-convert train features to tensors
        self.X_train_clin_t = torch.tensor(X_train_clin, dtype=torch.float32, device=self.device)
        self.X_train_lab_t = torch.tensor(X_train_lab, dtype=torch.float32, device=self.device)
        self.train_edge_index_clin = self.train_edge_index_clin.to(self.device)
        self.train_edge_weight_clin = self.train_edge_weight_clin.to(self.device)
        self.train_edge_index_lab = self.train_edge_index_lab.to(self.device)
        self.train_edge_weight_lab = self.train_edge_weight_lab.to(self.device)

        # Aggressive memory cleanup
        del X_train_clin, X_train_lab, y_train, checkpoint
        gc.collect()

    def _transform_patient(self, patient_dict: dict) -> np.ndarray:
        if self.scaler is None:
            raw_arr = np.array(
                [float(patient_dict.get(col, 0.0)) for col in self._valid_cols],
                dtype=np.float64,
            )
            nan_mask = np.isnan(raw_arr)
            if nan_mask.any():
                raw_arr[nan_mask] = self._medians[nan_mask]
            scaled = (raw_arr - self._means) / self._scales
            return scaled[self._support_idx].reshape(1, -1)

        raw_arr = np.array(
            [[float(patient_dict.get(col, 0.0)) for col in self._valid_cols]],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            x_imp = self.scaler.num_imputer.transform(raw_arr)
            x_scl = self.scaler.scaler.transform(x_imp)
            return self.scaler.variance_selector.transform(x_scl)

    def predict(self, patient_dict: dict) -> float:
        # 1. Parse and Scale Features
        scaled_features = self._transform_patient(patient_dict)

        # Split into Clin and Lab
        clin_scaled = scaled_features[:, self._clin_indices].astype(np.float32)
        lab_scaled = scaled_features[:, self._lab_indices].astype(np.float32)

        # 2. Build Bidirectional Query Edges (Connect to Train Graph symmetrically as in training/eval)
        q_ei_clin, q_ew_clin = self.builder_clin.build_query_graph(clin_scaled)
        q_ei_clin[0] += self.N_train
        q_clin_src = torch.cat([q_ei_clin[0], q_ei_clin[1]])
        q_clin_dst = torch.cat([q_ei_clin[1], q_ei_clin[0]])
        bidir_ei_clin = torch.stack([q_clin_src, q_clin_dst], dim=0).to(self.device)
        bidir_ew_clin = torch.cat([q_ew_clin, q_ew_clin]).to(self.device)

        q_ei_lab, q_ew_lab = self.builder_lab.build_query_graph(lab_scaled)
        q_ei_lab[0] += self.N_train
        q_lab_src = torch.cat([q_ei_lab[0], q_ei_lab[1]])
        q_lab_dst = torch.cat([q_ei_lab[1], q_ei_lab[0]])
        bidir_ei_lab = torch.stack([q_lab_src, q_lab_dst], dim=0).to(self.device)
        bidir_ew_lab = torch.cat([q_ew_lab, q_ew_lab]).to(self.device)

        # 3. Concatenate to Full Graph
        full_x_clin = torch.cat([self.X_train_clin_t, torch.tensor(clin_scaled, device=self.device)])
        full_ei_clin = torch.cat([self.train_edge_index_clin, bidir_ei_clin], dim=1)
        full_ew_clin = torch.cat([self.train_edge_weight_clin, bidir_ew_clin])

        full_x_lab = torch.cat([self.X_train_lab_t, torch.tensor(lab_scaled, device=self.device)])
        full_ei_lab = torch.cat([self.train_edge_index_lab, bidir_ei_lab], dim=1)
        full_ew_lab = torch.cat([self.train_edge_weight_lab, bidir_ew_lab])

        # 4. Predict
        with torch.no_grad():
            logits, _, _, _, _ = self.model(
                full_x_clin, full_ei_clin, full_ew_clin,
                full_x_lab, full_ei_lab, full_ew_lab,
            )
            risk_score = float(torch.sigmoid(logits[-1]).item())

        return risk_score
