"""Loads configuration from environment variables and .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _get_bool_env(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"true", "1", "yes", "y", "t"}


def _get_float_env(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _get_int_env(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


@dataclass
class NIDSConfig:
    """Configuration settings for the NIDS."""

    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    dataset_path: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("DATASET_PATH", "data/raw/CICIDS2017.csv")
    )
    model_dir: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("MODEL_PATH", "models")
    )
    database_path: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("DATABASE_PATH", "data/nids.db")
    )
    processed_data_dir: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "processed"
    )
    fixture_dataset_path: Path = field(
        default_factory=lambda: BASE_DIR / "tests" / "fixtures" / "sample_cicids2017.csv"
    )
    reports_dir: Path = field(
        default_factory=lambda: BASE_DIR / "reports"
    )
    logs_dir: Path = field(
        default_factory=lambda: BASE_DIR / "logs"
    )

    # Capture & Alert Settings
    network_interface: Optional[str] = field(
        default_factory=lambda: os.getenv("INTERFACE", None)
    )
    alert_threshold: float = field(
        default_factory=lambda: _get_float_env("ALERT_THRESHOLD", 0.75)
    )
    alert_aggregation_window_seconds: int = field(
        default_factory=lambda: _get_int_env("ALERT_AGGREGATION_WINDOW_SECONDS", 60)
    )

    # Flags
    anomaly_detection_enabled: bool = field(
        default_factory=lambda: _get_bool_env("ANOMALY_DETECTION_ENABLED", True)
    )
    explainability_enabled: bool = field(
        default_factory=lambda: _get_bool_env("EXPLAINABILITY_ENABLED", True)
    )
    anonymize_ips: bool = field(
        default_factory=lambda: _get_bool_env("ANONYMIZE_IPS", False)
    )

    # Model & Reproducibility
    active_model_version: str = field(
        default_factory=lambda: os.getenv("ACTIVE_MODEL_VERSION", "xgboost_v1")
    )
    random_seed: int = field(
        default_factory=lambda: _get_int_env("RANDOM_SEED", 42)
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper()
    )

    def ensure_directories(self) -> None:
        """Create standard required directory tree if not present."""
        for directory in [
            self.model_dir,
            self.database_path.parent,
            self.processed_data_dir,
            self.fixture_dataset_path.parent,
            self.reports_dir,
            self.logs_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


config = NIDSConfig()
config.ensure_directories()
