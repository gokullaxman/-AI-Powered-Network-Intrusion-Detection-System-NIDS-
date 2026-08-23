"""Unit tests for ML models, metrics calculation, and anomaly detection."""

import numpy as np
import pytest
from src.anomaly_detector import AnomalyDetector
from src.evaluate import calculate_binary_metrics, calculate_multiclass_metrics


def test_detection_rate_and_fpr_calculation():
    # 80 Actual Attacks (class 1), 20 Benign (class 0)
    # TP=76, FN=4 => Detection Rate (Recall on Attack) = 76/80 = 0.95
    # TN=18, FP=2 => FPR = 2/20 = 0.10
    y_true = np.array([1]*80 + [0]*20)
    y_pred = np.array([1]*76 + [0]*4 + [1]*2 + [0]*18)

    metrics = calculate_binary_metrics(y_true, y_pred)
    assert metrics["detection_rate"] == 0.95
    assert metrics["fpr"] == 0.10
    assert metrics["accuracy"] == 0.94


def test_multiclass_metrics():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 1])
    class_names = ["BENIGN", "DoS", "DDoS"]

    multi_m = calculate_multiclass_metrics(y_true, y_pred, class_names)
    assert "macro_f1" in multi_m
    assert "per_class" in multi_m
    assert "BENIGN" in multi_m["per_class"]
    assert multi_m["per_class"]["BENIGN"]["precision"] == 1.0


def test_anomaly_detector_training_and_scoring():
    X_benign = np.random.normal(0, 1, (200, 10))
    detector = AnomalyDetector(contamination=0.05, random_seed=42)
    detector.fit(X_benign)

    assert hasattr(detector, "score_min_")
    assert hasattr(detector, "score_max_")
    assert detector.score_max_ > detector.score_min_

    # Inliers vs Outliers
    X_test_normal = np.random.normal(0, 1, (20, 10))
    X_test_outlier = np.random.uniform(50, 100, (20, 10))

    is_anom_norm, scores_norm = detector.predict(X_test_normal)
    is_anom_out, scores_out = detector.predict(X_test_outlier)

    # Outliers should be flagged as anomalies
    assert is_anom_out.sum() > is_anom_norm.sum()
    assert scores_out.mean() > scores_norm.mean()


def test_anomaly_detector_single_sample_scoring():
    X_benign = np.random.normal(0, 1, (200, 10))
    detector = AnomalyDetector(contamination=0.05, random_seed=42)
    detector.fit(X_benign)

    single_sample = np.random.normal(0, 1, (1, 10))
    is_anom, scores = detector.predict(single_sample)

    assert len(is_anom) == 1
    assert len(scores) == 1
    assert 0.0 <= scores[0] <= 1.0
