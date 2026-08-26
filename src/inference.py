import json
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gc

import __main__
from src.similarity import InductiveKNNGraphBuilder
from src.gnn_models import MultiViewGraphAKI_GATv2
from src.feature_engineering_pipeline import ClinicalDataPreprocessor

__main__.ClinicalDataPreprocessor = ClinicalDataPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

class InferenceEngine:
    def __init__(self):
        # 1. Load Global Scaler
        self.scaler = joblib.load(MODELS_DIR / "clinical_preprocessor.pkl")
            
        with open(MODELS_DIR / "feature_columns.json", "r") as f:
            feat_cols = json.load(f)
            self.all_cols = feat_cols["clinical_features"]  # This array has both clin and lab from old naming
            # We need to manually separate them like in build_multimodal_graphs.py
            self.lab_cols = ['creatinine', 'hemoglobin', 'platelets', 'sodium', 'potassium', 'glucose', 'bun', 'albumin', 'ast', 'alt']
            self.clin_cols = [c for c in self.all_cols if c not in self.lab_cols]

        # 2. Load Train Dataset (Anchor Graph)
        # Load directly as float32 to save memory
        train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
        X_train_clin = train_df[self.clin_cols].values.astype(np.float32)
        X_train_lab = train_df[self.lab_cols].values.astype(np.float32)
        y_train = train_df["aki_label"].values.astype(np.int64)

        # 3. Fit Inductive Graph Builders
        self.builder_clin = InductiveKNNGraphBuilder(k=5, weighting_strategy="clinical_prior", feature_names=self.clin_cols)
        self.train_edge_index_clin, self.train_edge_weight_clin = self.builder_clin.fit_train(X_train_clin, y_train)

        self.builder_lab = InductiveKNNGraphBuilder(k=5, weighting_strategy="clinical_prior", feature_names=self.lab_cols)
        self.train_edge_index_lab, self.train_edge_weight_lab = self.builder_lab.fit_train(X_train_lab, y_train)

        # 4. Load Neural Network
        self.device = torch.device("cpu")
        checkpoint = torch.load(MODELS_DIR / "best_graphaki_mv.pt", map_location=self.device, weights_only=True)
        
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
            dropout=dropout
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
        del train_df
        del X_train_clin
        del X_train_lab
        del y_train
        gc.collect()

    def predict(self, patient_dict: dict) -> float:
        # 1. Parse and Scale Features
        # The scaler expects ALL original columns (even those that were dropped by VarianceThreshold)
        raw_df = pd.DataFrame([{col: patient_dict.get(col, 0.0) for col in self.scaler.valid_numerical_cols_}])
        scaled_features = self.scaler.transform(raw_df)
        
        # Split into Clin and Lab
        scaled_df = pd.DataFrame(scaled_features, columns=self.all_cols)
        clin_scaled = scaled_df[self.clin_cols].values.astype(np.float32)
        lab_scaled = scaled_df[self.lab_cols].values.astype(np.float32)

        # 2. Build Query Edges (Connect to Train Graph)
        query_ei_clin, query_ew_clin = self.builder_clin.build_query_graph(clin_scaled)
        query_ei_clin[0] += self.N_train  # Offset new node index
        
        query_ei_lab, query_ew_lab = self.builder_lab.build_query_graph(lab_scaled)
        query_ei_lab[0] += self.N_train

        # 3. Concatenate to Full Graph
        full_x_clin = torch.cat([self.X_train_clin_t, torch.tensor(clin_scaled, device=self.device)])
        full_ei_clin = torch.cat([self.train_edge_index_clin, query_ei_clin.to(self.device)], dim=1)
        full_ew_clin = torch.cat([self.train_edge_weight_clin, query_ew_clin.to(self.device)])

        full_x_lab = torch.cat([self.X_train_lab_t, torch.tensor(lab_scaled, device=self.device)])
        full_ei_lab = torch.cat([self.train_edge_index_lab, query_ei_lab.to(self.device)], dim=1)
        full_ew_lab = torch.cat([self.train_edge_weight_lab, query_ew_lab.to(self.device)])

        # 4. Predict
        with torch.no_grad():
            logits, _, _, _, _ = self.model(
                full_x_clin, full_ei_clin, full_ew_clin,
                full_x_lab, full_ei_lab, full_ew_lab
            )
            probs = torch.sigmoid(logits).cpu().numpy()
            
        # The new patient is the very last node
        risk_score = float(probs[-1])
        return risk_score
