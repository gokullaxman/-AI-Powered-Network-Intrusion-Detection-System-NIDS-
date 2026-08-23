"""Unit tests for dataset loading and label standardization."""

from pathlib import Path
import pytest
import pandas as pd
from src.data_loader import NIDSDataLoader, LABEL_MAPPING


def test_data_loader_fixture_loading():
    loader = NIDSDataLoader()
    df = loader.load_raw_data(nrows=100)
    assert len(df) == 100
    assert "Label" in df.columns or "label" in df.columns


def test_standardize_column_names():
    loader = NIDSDataLoader()
    raw_df = pd.DataFrame({" Flow Duration ": [100], "Total/Fwd-Packets": [5]})
    clean_df = loader.standardize_column_names(raw_df)
    assert "flow_duration" in clean_df.columns
    assert "total_per_fwd_packets" in clean_df.columns


def test_standardize_labels():
    loader = NIDSDataLoader()
    df = pd.DataFrame({"label": ["BENIGN", "DDoS", "Port Scan", "dos hulk", "unknown_attack"]})
    res_df = loader.standardize_labels(df)
    assert "attack_category" in res_df.columns
    assert "is_attack" in res_df.columns
    assert res_df.loc[0, "is_attack"] == 0
    assert res_df.loc[1, "is_attack"] == 1
    assert res_df.loc[1, "attack_category"] == "DDoS"
    assert res_df.loc[2, "attack_category"] == "Port Scan"
    assert res_df.loc[3, "attack_category"] == "DoS"


def test_metadata_isolation():
    loader = NIDSDataLoader()
    df = pd.DataFrame({
        "source_ip": ["192.168.1.1"],
        "destination_ip": ["10.0.0.1"],
        "flow_duration": [1000],
        "label": ["benign"],
    })
    cleaned = loader.standardize_labels(df)
    feat_df, meta_df = loader.process_and_split_metadata(cleaned)
    assert "source_ip" not in feat_df.columns
    assert "source_ip" in meta_df.columns
    assert "flow_duration" in feat_df.columns
