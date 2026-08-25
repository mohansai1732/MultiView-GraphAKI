# MultiView-GraphAKI

**MultiView-GraphAKI: A Multi-View Patient-Similarity Graph Neural Network for Early Postoperative Kidney Injury Prediction Using Open Surgical Data**

This repository contains the complete, mathematically verified, and end-to-end pipeline for predicting Acute Kidney Injury (AKI) using the high-fidelity **VitalDB** open surgical dataset.

## The Multi-View Architecture (MultiView-GraphAKI)
Our novel architecture solves the problem of feature dilution in multimodal patient data by avoiding concatenating sparse laboratory features with dense clinical features. Instead, it processes them orthogonally:
1. **Clinical Graph:** A patient-similarity graph built on demographic and surgical data (Age, BMI, Surgery Type).
2. **Laboratory Graph:** A patient-similarity graph built on metabolic and renal vitals (Creatinine, BUN, Sodium, etc).

A **Cross-Graph Attention Mechanism** (Gated Fusion) learns to intelligently combine the embeddings from both graphs, significantly outperforming traditional Single-View GNNs.

## Directory Structure
- `src/`: The core pipeline scripts (data downloading, feature engineering, graph construction, multiview models, and evaluation).
- `data/`: Contains the downloaded raw VitalDB CSVs and the processed PyTorch Geometric (`.pt`) graph tensors. *(Required for the pipeline to run)*.
- `results/`: Contains the final performance CSVs, high-resolution (300 DPI) publication plots, and the comprehensive markdown research report.
- `models/`: Contains the saved PyTorch weights for the best trained models.

## Running the Pipeline

To run the entire pipeline from start to finish (downloading data, building graphs, training the model, and generating the final evaluation report):

```powershell
python run_pipeline.py
```

### Generated Artifacts
After running the pipeline, the following publication-ready files will be generated in `results/`:
- `final_model_comparison.csv`: Metrics (AUROC, AUPRC, Sensitivity, Specificity, Accuracy) comparing MultiView-GraphAKI against Random Forest, XGBoost, Logistic Regression, and Single-View GNN baselines.
- `plots/`: High-resolution PNGs of the ROC curves, PR curves, Confusion Matrices, and Multi-View Feature Importance.
- `final_report.md`: A highly detailed, automated research report outlining the methodology, dataset structure, and findings.
