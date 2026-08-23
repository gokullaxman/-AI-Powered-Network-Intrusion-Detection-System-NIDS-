"""Feature Engineering module for AI-Powered NIDS.

Derives behavioral network features (packet rates, byte ratios, connection dynamics)
strictly from flow metadata and timing statistics without inspecting encrypted payloads.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd

from src.logger import logger


class FeatureEngineer:
    """Calculates derived behavioral features for network flow records."""

    def __init__(self):
        self.engineered_feature_names: List[str] = [
            "packets_per_second",
            "bytes_per_second",
            "forward_backward_ratio",
            "connection_rate",
            "average_packet_size",
            "fwd_bwd_byte_ratio",
            "syn_ack_ratio",
            "header_to_payload_ratio",
        ]

    @staticmethod
    def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to lower snake_case and deduplicate."""
        clean_cols = {}
        for col in df.columns:
            cleaned = str(col).strip().replace("/", "_per_").replace(" ", "_").replace("-", "_").lower()
            while "__" in cleaned:
                cleaned = cleaned.replace("__", "_")
            clean_cols[col] = cleaned
        renamed = df.rename(columns=clean_cols)
        return renamed.loc[:, ~renamed.columns.duplicated(keep="first")]

    def extract_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive behavioral features from base flow metadata columns."""
        out_df = df.copy()
        norm_df = self._standardize_column_names(df)

        # Find duration column (in microseconds or seconds)
        duration_col = None
        for cand in ["flow_duration", "duration", "flow_duration_ms", "flow_duration_us"]:
            if cand in norm_df.columns:
                duration_col = cand
                break

        # Duration in seconds (CICIDS2017 flow duration is in microseconds)
        if duration_col:
            dur_val = norm_df[duration_col]
            if isinstance(dur_val, pd.DataFrame):
                dur_val = dur_val.iloc[:, 0]
            dur_sec = dur_val.astype(float) / 1e6
            dur_sec = dur_sec.clip(lower=1e-6)
        else:
            dur_sec = pd.Series(1.0, index=norm_df.index)

        def _get_series(frame: pd.DataFrame, key: str, default: pd.Series) -> pd.Series:
            if key in frame.columns:
                val = frame[key]
                return val.iloc[:, 0].astype(float) if isinstance(val, pd.DataFrame) else val.astype(float)
            return default.astype(float)

        # Forward / Backward Packets
        fwd_pkts = _get_series(norm_df, "total_fwd_packets", _get_series(norm_df, "fwd_pkts", pd.Series(1, index=norm_df.index)))
        bwd_pkts = _get_series(norm_df, "total_backward_packets", _get_series(norm_df, "bwd_pkts", pd.Series(0, index=norm_df.index)))
        tot_pkts = (fwd_pkts + bwd_pkts).clip(lower=1)

        # Forward / Backward Bytes
        fwd_bytes = _get_series(norm_df, "total_length_of_fwd_packets", _get_series(norm_df, "fwd_bytes", pd.Series(0, index=norm_df.index)))
        bwd_bytes = _get_series(norm_df, "total_length_of_bwd_packets", _get_series(norm_df, "bwd_bytes", pd.Series(0, index=norm_df.index)))
        tot_bytes = (fwd_bytes + bwd_bytes).clip(lower=0)

        # 1. Packets per second
        out_df["packets_per_second"] = tot_pkts / dur_sec

        # 2. Bytes per second
        out_df["bytes_per_second"] = tot_bytes / dur_sec

        # 3. Forward to Backward Packet Ratio
        out_df["forward_backward_ratio"] = fwd_pkts / bwd_pkts.clip(lower=1.0)

        # 4. Connection Rate (Flow dynamics)
        out_df["connection_rate"] = tot_pkts / dur_sec

        # 5. Average Packet Size
        out_df["average_packet_size"] = tot_bytes / tot_pkts

        # 6. Forward to Backward Byte Ratio
        out_df["fwd_bwd_byte_ratio"] = fwd_bytes / bwd_bytes.clip(lower=1.0)

        # 7. SYN to ACK flag ratio
        syn_flags = _get_series(norm_df, "syn_flag_count", pd.Series(0, index=norm_df.index))
        ack_flags = _get_series(norm_df, "ack_flag_count", pd.Series(0, index=norm_df.index))
        out_df["syn_ack_ratio"] = (syn_flags + 1.0) / (ack_flags + 1.0)

        # 8. Header to Payload / Total Bytes Ratio
        fwd_hdr = _get_series(norm_df, "fwd_header_length", pd.Series(20, index=norm_df.index))
        bwd_hdr = _get_series(norm_df, "bwd_header_length", pd.Series(20, index=norm_df.index))
        tot_hdr = fwd_hdr + bwd_hdr
        out_df["header_to_payload_ratio"] = tot_hdr / (tot_bytes + 1.0)

        logger.debug(f"Engineered {len(self.engineered_feature_names)} behavioral features.")
        return out_df
