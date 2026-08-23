"""Dataset loading and ingestion module for AI-Powered NIDS.

Supports CICIDS2017, CSE-CIC-IDS2018, and generic flow CSV datasets.
Performs column normalization, label standardization, duplicate removal,
and IP/identifier isolation to prevent address overfitting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import config
from src.logger import logger

# Canonical attack category mapping for standardizing diverse IDS dataset labels
LABEL_MAPPING = {
    # Benign
    "benign": "BENIGN",
    "normal": "BENIGN",
    # DoS
    "dos": "DoS",
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    "heartbleed": "DoS",
    # DDoS
    "ddos": "DDoS",
    "ddos loic-http": "DDoS",
    "ddos hoic": "DDoS",
    # Port Scan
    "port scan": "Port Scan",
    "portscan": "Port Scan",
    # Brute Force
    "ftp-patator": "Brute Force",
    "ssh-patator": "Brute Force",
    "brute force": "Brute Force",
    "bruteforce": "Brute Force",
    # Botnet
    "bot": "Botnet",
    "botnet": "Botnet",
    "ares": "Botnet",
    # Web Attack
    "web attack – brute force": "Web Attack",
    "web attack – xss": "Web Attack",
    "web attack – sql injection": "Web Attack",
    "web attack": "Web Attack",
    # Infiltration
    "infiltration": "Infiltration",
    "infilteration": "Infiltration",
}

# Metadata identifier columns to keep for alerting & tracking but drop from ML features
METADATA_COLUMNS = [
    "source_ip",
    "destination_ip",
    "source_port",
    "destination_port",
    "timestamp",
    "flow_id",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
]


class NIDSDataLoader:
    """Loads, validates, and standardizes intrusion detection datasets."""

    def __init__(self, dataset_path: Optional[Union[str, Path]] = None):
        if dataset_path:
            self.dataset_path = Path(dataset_path)
        elif config.dataset_path.exists():
            self.dataset_path = config.dataset_path
        elif config.fixture_dataset_path.exists():
            self.dataset_path = config.fixture_dataset_path
        else:
            self.dataset_path = config.dataset_path

    def load_raw_data(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load CSV file or concat all CSVs in a directory."""
        path = self.dataset_path
        if not path.exists():
            # Fallback to fixture if primary dataset is not yet downloaded
            if config.fixture_dataset_path.exists():
                logger.warning(
                    f"Specified dataset path {path} does not exist. Falling back to fixture: {config.fixture_dataset_path}"
                )
                path = config.fixture_dataset_path
            else:
                msg = f"Dataset not found at {path} or fixture path {config.fixture_dataset_path}."
                logger.error(msg)
                raise FileNotFoundError(msg)

        logger.info(f"Loading dataset from: {path}")

        if path.is_file():
            df = pd.read_csv(path, nrows=nrows, low_memory=False)
        elif path.is_dir():
            csv_files = list(path.glob("*.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No CSV files found in directory {path}")
            dfs = [pd.read_csv(f, nrows=nrows, low_memory=False) for f in csv_files]
            df = pd.concat(dfs, ignore_index=True)
        else:
            raise ValueError(f"Invalid path: {path}")

        logger.info(f"Loaded raw dataset with shape: {df.shape}")
        return df

    def standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace, replace special characters, and lowercase column names."""
        clean_cols = {}
        for col in df.columns:
            cleaned = col.strip().replace("/", "_per_").replace(" ", "_").replace("-", "_").lower()
            # Remove repeated underscores
            while "__" in cleaned:
                cleaned = cleaned.replace("__", "_")
            clean_cols[col] = cleaned
        return df.rename(columns=clean_cols)

    def standardize_labels(self, df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
        """Standardize label column into canonical categories and binary targets."""
        if label_col not in df.columns:
            # Search for candidate label columns
            candidates = [c for c in df.columns if "label" in c or "class" in c or "attack" in c]
            if candidates:
                label_col = candidates[0]
            else:
                raise KeyError(f"Label column not found in dataset columns: {list(df.columns)}")

        # Clean string values
        df[label_col] = df[label_col].astype(str).str.strip().str.lower()
        
        # Map to canonical names
        df["attack_category"] = df[label_col].map(
            lambda x: LABEL_MAPPING.get(x, "Other" if x != "benign" else "BENIGN")
        )
        
        # Binary target: 0 for BENIGN, 1 for any ATTACK
        df["is_attack"] = (df["attack_category"] != "BENIGN").astype(int)

        logger.info(f"Class distribution:\n{df['attack_category'].value_counts()}")
        return df

    def process_and_split_metadata(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Separate IP/port metadata from statistical features and remove duplicates."""
        initial_len = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        dropped_dups = initial_len - len(df)
        if dropped_dups > 0:
            logger.info(f"Dropped {dropped_dups} duplicate records.")

        # Identify metadata columns present
        present_meta = [c for c in df.columns if c in METADATA_COLUMNS]
        meta_df = df[present_meta].copy() if present_meta else pd.DataFrame(index=df.index)

        # Feature dataframe keeps non-identifier columns
        drop_cols = present_meta + [c for c in ["label", "unnamed: 0"] if c in df.columns]
        feature_df = df.drop(columns=drop_cols)

        return feature_df, meta_df

    def load_and_prepare(
        self, nrows: Optional[int] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Complete ingestion pipeline: load, normalize names, standardize labels, split metadata."""
        raw_df = self.load_raw_data(nrows=nrows)
        cleaned_df = self.standardize_column_names(raw_df)
        labeled_df = self.standardize_labels(cleaned_df)
        feature_df, meta_df = self.process_and_split_metadata(labeled_df)
        return feature_df, meta_df
