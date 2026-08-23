"""Unsupervised anomaly detection using Isolation Forest and One-Class SVM trained on normal traffic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from src.config import config
from src.logger import logger


class AnomalyDetector:
    """Unsupervised anomaly detector trained on benign network traffic."""

    def __init__(
        self,
        model_type: str = "isolation_forest",  # "isolation_forest" or "one_class_svm"
        contamination: float = 0.02,
        random_seed: Optional[int] = None,
    ):
        self.model_type = model_type
        self.contamination = contamination
        self.random_seed = random_seed or config.random_seed
        self.is_fitted: bool = False
        self.score_min_: float = 0.0
        self.score_max_: float = 1.0

        if model_type == "one_class_svm":
            self.model = OneClassSVM(nu=contamination, kernel="rbf", gamma="scale")
        else:
            self.model = IsolationForest(
                n_estimators=100,
                contamination=contamination,
                random_state=self.random_seed,
                n_jobs=-1,
            )

    def fit(self, X_benign: np.ndarray) -> AnomalyDetector:
        """Fit anomaly detector strictly on benign network traffic."""
        logger.info(
            f"Training {self.model_type} on {len(X_benign)} BENIGN samples with contamination={self.contamination}..."
        )
        self.model.fit(X_benign)
        if hasattr(self.model, "score_samples"):
            train_scores = self.model.score_samples(X_benign)
            self.score_min_ = float(train_scores.min())
            self.score_max_ = float(train_scores.max())
        self.is_fitted = True
        logger.info("Anomaly detector training complete.")
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomaly labels (1 for anomaly, 0 for normal) and normalized anomaly scores [0, 1]."""
        if not self.is_fitted:
            raise RuntimeError("Anomaly detector must be fitted before calling predict.")

        raw_preds = self.model.predict(X)
        binary_anomalies = np.where(raw_preds == -1, 1, 0)

        # Normalize score between 0.0 and 1.0 (higher = more anomalous)
        if hasattr(self.model, "score_samples"):
            raw_scores = self.model.score_samples(X)
            score_range = self.score_max_ - self.score_min_
            if abs(score_range) > 1e-7:
                # Raw scores are negative where lower = more anomalous; invert so 1 is most anomalous
                norm_scores = 1.0 - (raw_scores - self.score_min_) / score_range
                norm_scores = np.clip(norm_scores, 0.0, 1.0)
            else:
                norm_scores = np.where(raw_preds == -1, 0.85, 0.15)
        else:
            norm_scores = np.where(raw_preds == -1, 0.85, 0.15)

        return binary_anomalies, norm_scores

    def save(self, output_path: Optional[Union[str, Path]] = None) -> Path:
        """Persist fitted anomaly detector to disk."""
        target_path = Path(output_path) if output_path else (config.model_dir / "anomaly_detector_v1.pkl")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)
        logger.info(f"Saved anomaly detector to: {target_path}")
        return target_path

    @classmethod
    def load(cls, input_path: Optional[Union[str, Path]] = None) -> AnomalyDetector:
        """Load fitted anomaly detector from disk."""
        target_path = Path(input_path) if input_path else (config.model_dir / "anomaly_detector_v1.pkl")
        if not target_path.exists():
            raise FileNotFoundError(f"Anomaly detector file not found at: {target_path}")
        detector = joblib.load(target_path)
        logger.info(f"Loaded anomaly detector from: {target_path}")
        return detector
