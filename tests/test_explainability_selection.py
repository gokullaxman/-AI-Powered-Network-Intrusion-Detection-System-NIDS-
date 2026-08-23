"""Unit tests for XAI feature attributions and feature selection."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from src.explainability import XAIExplainer
from src.feature_selection import FeatureSelector


def test_feature_selector_anova_and_importance():
    X = pd.DataFrame({
        "informative_1": np.array([1, 2, 1, 2, 10, 11, 10, 12]),
        "informative_2": np.array([5, 6, 5, 7, 20, 22, 21, 23]),
        "noise_1": np.random.randn(8),
        "noise_2": np.random.randn(8),
    })
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    selector = FeatureSelector(method="importance", top_k=2, random_seed=42)
    X_selected = selector.fit_transform(X, y)

    assert X_selected.shape[1] == 2
    assert len(selector.selected_feature_names) == 2


def test_xai_explainer_attribution():
    X = np.random.randn(50, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X, y)

    feat_names = ["flow_rate", "packet_size", "syn_count", "duration"]
    explainer = XAIExplainer(model=rf, feature_names=feat_names)

    sample = np.array([1.5, -0.8, 2.1, 0.4])
    explanation = explainer.explain_instance(sample, top_k=3)

    assert "disclaimer" in explanation
    assert "top_contributing_features" in explanation
    assert len(explanation["top_contributing_features"]) == 3
    assert explanation["top_contributing_features"][0]["rank"] == 1


def test_xai_explainer_mlp():
    X = np.random.randn(50, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=50, random_state=42)
    mlp.fit(X, y)

    feat_names = ["flow_rate", "packet_size", "syn_count", "duration"]
    bg_samples = X[:20]
    explainer = XAIExplainer(model=mlp, feature_names=feat_names, background_samples=bg_samples)

    sample = np.array([1.5, -0.8, 2.1, 0.4])
    explanation = explainer.explain_instance(sample, top_k=3)

    assert "disclaimer" in explanation
    assert "top_contributing_features" in explanation
    assert len(explanation["top_contributing_features"]) == 3
