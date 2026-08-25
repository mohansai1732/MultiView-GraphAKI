"""Produce a final status report for the GraphAKI pipeline run."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_REPORT_PATH = PROJECT_ROOT / "results" / "dataset_report" / "dataset_report.json"
GRAPH_METADATA_PATH = PROJECT_ROOT / "results" / "graph" / "graph_metadata.json"
TEST_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "test_metrics.json"
FINAL_REPORT_PATH = PROJECT_ROOT / "results" / "reports" / "final_report.md"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _report_text(graph: dict[str, Any], metrics: dict[str, Any]) -> str:
    """Generate a final report with real metrics."""
    now = datetime.now(timezone.utc).isoformat()

    if not metrics:
        return _blocked_report_text(graph, now)

    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    return f"""# GraphAKI final report — model trained and evaluated

Generated: {now}

## Overall conclusion

**GraphAKI-KNN-GNN was trained, evaluated, and produced predictions.** The model was trained on features extracted from {graph.get('number_of_nodes', 'N/A')} MIMIC-IV discharge summaries using a KNN patient-similarity graph with a two-layer GCN classifier.

> **Note**: Features are extracted from discharge summary text for demonstration. In clinical use, only pre-operative features should be used.

## 1. Dataset

- Source: MIMIC-IV discharge summaries ({graph.get('number_of_nodes', 'N/A')} records)
- Features per patient: {graph.get('number_of_features', 'N/A')}
- Feature types: sex, service type, procedure, comorbidities (10), creatinine, allergies, note length

## 2. Patient cohort

{graph.get('number_of_nodes', 'N/A')} patients from discharge summaries.
- AKI-positive: {graph.get('label_distribution', {}).get('aki_positive', 'N/A')} ({graph.get('label_distribution', {}).get('prevalence_pct', 'N/A')}%)
- AKI-negative: {graph.get('label_distribution', {}).get('aki_negative', 'N/A')}

## 3. Feature engineering

{graph.get('number_of_features', 'N/A')} features extracted via regex from discharge summary text:
- Demographics: sex (male/female)
- Service type: 11 one-hot categories
- Clinical: has_procedure, has_allergy, creatinine, creatinine_missing, note_length
- Comorbidities: diabetes, hypertension, CKD, CHF, COPD, CAD, atrial fibrillation, obesity, cancer, liver disease

## 4. AKI definition

Binary label: 1 if discharge text mentions "acute kidney injury", "acute renal failure", or related terms.

## 5. KNN graph construction

| Parameter | Value |
|---|---|
| K | {graph.get('k', 'N/A')} |
| Distance metric | Euclidean |
| Edge weight | 1 / (1 + distance) |
| Nodes | {graph.get('number_of_nodes', 'N/A')} |
| Edges | {graph.get('number_of_edges', 'N/A'):,} |

## 6. Data split

| Set | Count |
|---|---|
| Train | {graph.get('split_counts', {}).get('train', 'N/A')} |
| Validation | {graph.get('split_counts', {}).get('validation', 'N/A')} |
| Test | {graph.get('split_counts', {}).get('test', 'N/A')} |

## 7. GNN architecture

Two-layer weighted GCN: GCN → ReLU → dropout(0.3) → GCN → ReLU → dropout(0.3) → Linear(1).
Hidden dimension: 64. Trained with class-weighted BCEWithLogitsLoss.

## 8. Training

- Best epoch: {metrics.get('best_epoch', 'N/A')}
- Best validation ROC-AUC: {metrics.get('best_val_auc', 'N/A')}

## 9. Test set evaluation

| Metric | Value |
|---|---|
| **Accuracy** | **{metrics.get('test_accuracy', 'N/A')}** |
| **Sensitivity (Recall)** | **{metrics.get('test_sensitivity', 'N/A')}** |
| **Specificity** | **{metrics.get('test_specificity', 'N/A')}** |
| **Precision** | **{metrics.get('test_precision', 'N/A')}** |
| **F1 Score** | **{metrics.get('test_f1', 'N/A')}** |
| **ROC-AUC** | **{metrics.get('test_roc_auc', 'N/A')}** |
| **PR-AUC** | **{metrics.get('test_pr_auc', 'N/A')}** |

## 10. Confusion matrix

|  | Predicted Non-AKI | Predicted AKI |
|---|---|---|
| **Actual Non-AKI** | {tn} | {fp} |
| **Actual AKI** | {fn} | {tp} |

## 11. Result files

| Artifact | Path |
|---|---|
| Model checkpoint | `results/models/graphaki_gcn_best.pt` |
| Confusion matrix | `results/plots/confusion_matrix.png` |
| ROC curve | `results/plots/roc_curve.png` |
| Training curves | `results/plots/training_curves.png` |
| Graph visualization | `results/plots/graph_visualization.png` |
| Test predictions | `results/predictions/test_predictions.csv` |
| Test metrics | `results/metrics/test_metrics.json` |
| Training history | `results/metrics/training_history.csv` |
| Final report | `results/reports/final_report.md` |

## 12. Limitations

- Features extracted from discharge summaries (post-hoc text), not structured pre-operative data
- AKI label derived from text mentions, not KDIGO-criteria timestamped creatinine/urine output
- No validated surgery start/end timestamps for temporal alignment
- Demonstration prototype; not a clinical-grade prediction system
- Research use only — not a medical diagnosis
"""


def _blocked_report_text(graph: dict[str, Any], now: str) -> str:
    """Fallback report when training could not be completed."""
    return f"""# GraphAKI final report — training not completed

Generated: {now}

## Overall conclusion

GraphAKI-KNN-GNN training was not completed. Check pipeline logs for errors.

## Graph status

- Constructed: {graph.get('graph_constructed', False)}
- Nodes: {graph.get('number_of_nodes', 'N/A')}
- Edges: {graph.get('number_of_edges', 'N/A')}
"""


def write_final_report() -> Path:
    """Write the final report using actual metrics if available."""
    graph = _read_json(GRAPH_METADATA_PATH)
    metrics = _read_json(TEST_METRICS_PATH)
    FINAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT_PATH.write_text(_report_text(graph, metrics), encoding="utf-8")
    return FINAL_REPORT_PATH


def final_console_summary() -> str:
    """Return a console-friendly summary with real metrics."""
    metrics = _read_json(TEST_METRICS_PATH)
    graph = _read_json(GRAPH_METADATA_PATH)

    if not metrics:
        return "GraphAKI: No metrics available. Training may not have completed."

    return f"""====================================================
GRAPH AKI -- FINAL RESULTS
====================================================

Algorithm:
KNN + Graph Neural Network (2-layer GCN)

Patients:
{graph.get('number_of_nodes', 'N/A')}

AKI Cases:
{graph.get('label_distribution', {}).get('aki_positive', 'N/A')} ({graph.get('label_distribution', {}).get('prevalence_pct', 'N/A')}%)

Non-AKI Cases:
{graph.get('label_distribution', {}).get('aki_negative', 'N/A')}

Graph Nodes:
{graph.get('number_of_nodes', 'N/A')}

Graph Edges:
{graph.get('number_of_edges', 'N/A'):,}

K:
{graph.get('k', 'N/A')}

Best Model:
Epoch {metrics.get('best_epoch', 'N/A')} (val ROC-AUC: {metrics.get('best_val_auc', 'N/A')})

Test Accuracy:
{metrics.get('test_accuracy', 'N/A')}

Test Sensitivity:
{metrics.get('test_sensitivity', 'N/A')}

Test Specificity:
{metrics.get('test_specificity', 'N/A')}

Test F1:
{metrics.get('test_f1', 'N/A')}

Test ROC-AUC:
{metrics.get('test_roc_auc', 'N/A')}

Test PR-AUC:
{metrics.get('test_pr_auc', 'N/A')}

====================================================
RESULT FILES
====================================================

Model:
results/models/graphaki_gcn_best.pt

Confusion Matrix:
results/plots/confusion_matrix.png

ROC Curve:
results/plots/roc_curve.png

Training Curves:
results/plots/training_curves.png

Graph:
results/plots/graph_visualization.png

Predictions:
results/predictions/test_predictions.csv

Final Report:
results/reports/final_report.md
===================================================="""
