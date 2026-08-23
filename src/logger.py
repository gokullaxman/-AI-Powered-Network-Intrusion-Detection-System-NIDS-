"""Sets up rotating file and console logging."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from src.config import config

# Sensitive patterns to scrub from log outputs
SENSITIVE_PATTERNS = [
    (re.compile(r"password\s*=\s*[^\s,;]+", re.IGNORECASE), "password=***"),
    (re.compile(r"api[_-]?key\s*=\s*[^\s,;]+", re.IGNORECASE), "api_key=***"),
    (re.compile(r"token\s*=\s*[^\s,;]+", re.IGNORECASE), "token=***"),
    (re.compile(r"secret\s*=\s*[^\s,;]+", re.IGNORECASE), "secret=***"),
]


class SanitizingFormatter(logging.Formatter):
    """Custom formatter to strip sensitive credentials and raw payload data."""

    def format(self, record: logging.LogRecord) -> str:
        original = super().format(record)
        sanitized = original
        for pattern, replacement in SENSITIVE_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized


def setup_logger(
    name: str = "nids",
    log_file: Optional[Path] = None,
    level: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5,
) -> logging.Logger:
    """Set up and configure a structured rotating logger."""
    logger = logging.getLogger(name)
    log_level_str = level or config.log_level
    numeric_level = getattr(logging, log_level_str.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Avoid duplicate handlers if setup_logger is called repeatedly
    if logger.handlers:
        return logger

    # Ensure log directory exists
    target_log_file = log_file or (config.logs_dir / "nids.log")
    target_log_file.parent.mkdir(parents=True, exist_ok=True)

    # Log format
    format_str = "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
    formatter = SanitizingFormatter(format_str, datefmt="%Y-%m-%d %H:%M:%S")

    # File Handler (Rotating)
    file_handler = RotatingFileHandler(
        target_log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(numeric_level)
    logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(numeric_level)
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger


logger = setup_logger("nids")
