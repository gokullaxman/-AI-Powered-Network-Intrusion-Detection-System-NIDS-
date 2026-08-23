"""Unit tests for feature engineering and derived behavioral network metrics."""

import pandas as pd
import pytest
from src.feature_engineering import FeatureEngineer


def test_derived_features_calculation():
    engineer = FeatureEngineer()
    df = pd.DataFrame({
        "flow_duration": [1000000.0],  # 1 second in us
        "total_fwd_packets": [10.0],
        "total_backward_packets": [5.0],
        "total_length_of_fwd_packets": [1000.0],
        "total_length_of_bwd_packets": [500.0],
        "syn_flag_count": [1],
        "ack_flag_count": [1],
        "fwd_header_length": [200],
        "bwd_header_length": [100],
    })

    out = engineer.extract_derived_features(df)

    assert "packets_per_second" in out.columns
    assert "bytes_per_second" in out.columns
    assert "forward_backward_ratio" in out.columns
    assert "connection_rate" in out.columns
    assert "average_packet_size" in out.columns

    assert out.loc[0, "packets_per_second"] == pytest.approx(15.0, 0.1)
    assert out.loc[0, "bytes_per_second"] == pytest.approx(1500.0, 0.1)
    assert out.loc[0, "forward_backward_ratio"] == pytest.approx(2.0, 0.1)
    assert out.loc[0, "average_packet_size"] == pytest.approx(100.0, 0.1)
