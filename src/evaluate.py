"""Model Evaluation and Benchmark Metrics module for AI-Powered NIDS.

Computes Detection Rate, Precision, Recall, F1, FPR, FNR, ROC-AUC,
and generates confusion matrices and comparison charts strictly on validation
data (with one final score on the test set).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import config
from src.logger import logger


class _NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder converting numpy types to native Python types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def calculate_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive binary evaluation metrics with exact Detection Rate definition.

    - Detection Rate: Recall on the positive (ATTACK=1) class (TP / (TP + FN))
    - FPR: False Positive Rate (FP / (FP + TN))
    - FNR: False Negative Rate (FN / (TP + FN))
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    detection_rate = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    roc_auc = 0.5
    if y_proba is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_proba))
        except Exception:
            roc_auc = 0.5

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "detection_rate": round(detection_rate, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def calculate_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Calculate multiclass macro, weighted, and per-category metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    
    # Per-class metrics
    per_class = {}
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    for cname in class_names:
        if cname in report:
            per_class[cname] = {
                "precision": round(report[cname]["precision"], 4),
                "recall": round(report[cname]["recall"], 4),
                "f1_score": round(report[cname]["f1-score"], 4),
                "support": int(report[cname]["support"]),
            }

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def generate_roc_curve_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, List[float]]:
    """Compute ROC curve points (FPR, TPR, thresholds) for dashboard visualization."""
    try:
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        return {
            "fpr": [round(float(x), 4) for x in fpr.tolist()],
            "tpr": [round(float(x), 4) for x in tpr.tolist()],
            "thresholds": [round(float(x), 4) for x in thresholds.tolist()],
        }
    except Exception as exc:
        logger.warning(f"Failed to generate ROC curve data: {exc}")
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "thresholds": [1.0, 0.0]}


def generate_pr_curve_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, List[float]]:
    """Compute Precision-Recall curve points for dashboard visualization."""
    try:
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        return {
            "precision": [round(float(x), 4) for x in precision.tolist()],
            "recall": [round(float(x), 4) for x in recall.tolist()],
            "thresholds": [round(float(x), 4) for x in thresholds.tolist()],
        }
    except Exception as exc:
        logger.warning(f"Failed to generate PR curve data: {exc}")
        return {"precision": [1.0, 0.0], "recall": [0.0, 1.0], "thresholds": [1.0, 0.0]}


def save_evaluation_report(
    results: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Save evaluation metrics and benchmark tables as JSON."""
    target_path = Path(output_path) if output_path else (config.reports_dir / "evaluation_results.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, cls=_NumpyEncoder)
    logger.info(f"Saved evaluation report to: {target_path}")
    return target_path
