"""Unit tests for preprocessing pipeline, infinite/NaN handling, and leakage guard."""

import numpy as np
import pandas as pd
import pytest
from src.preprocessing import PreprocessingPipeline, split_data_leakage_free


def test_infinite_and_nan_handling():
    pipeline = PreprocessingPipeline()
    df_train = pd.DataFrame({
        "feat_a": [1.0, 2.0, np.inf, -np.inf, np.nan, 5.0],
        "feat_b": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    cleaned = pipeline.clean_infinite_and_nan(df_train, is_training=True)
    assert not np.isinf(cleaned.values).any()
    assert not np.isnan(cleaned.values).any()
    assert pipeline.imputation_values["feat_a"] > 0


def test_leakage_free_split():
    df = pd.DataFrame({
        "feat_1": np.random.randn(200),
        "feat_2": np.random.randn(200),
        "is_attack": [0]*100 + [1]*100,
        "attack_category": ["BENIGN"]*100 + ["DoS"]*50 + ["DDoS"]*50,
    })
    (
        X_train, X_val, X_test,
        y_train_bin, y_val_bin, y_test_bin,
        y_train_multi, y_val_multi, y_test_multi,
    ) = split_data_leakage_free(df, test_size=0.15, val_size=0.15, random_seed=42)

    assert len(X_train) + len(X_val) + len(X_test) == 200
    assert abs(len(X_train) - 140) <= 2
    assert abs(len(X_val) - 30) <= 2
    assert len(X_test) == 30
    assert "is_attack" not in X_train.columns
    assert "attack_category" not in X_train.columns


def test_pipeline_fit_transform_persistence(tmp_path):
    pipeline = PreprocessingPipeline()
    X_train = pd.DataFrame({"feat_1": [1.0, 2.0, 3.0], "feat_2": [10.0, 20.0, 30.0]})
    y_multi = pd.Series(["BENIGN", "DoS", "DDoS"])

    X_scaled = pipeline.fit_transform(X_train, y_multi)
    assert X_scaled.shape == (3, 2)
    assert pipeline.is_fitted

    save_file = tmp_path / "pipeline.pkl"
    pipeline.save(save_file)
    assert save_file.exists()

    loaded_pipe = PreprocessingPipeline.load(save_file)
    assert loaded_pipe.is_fitted
    assert loaded_pipe.feature_columns == ["feat_1", "feat_2"]
