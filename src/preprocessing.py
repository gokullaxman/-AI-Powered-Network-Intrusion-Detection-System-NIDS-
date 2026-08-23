"""Data Preprocessing and Pipeline Persistence module for AI-Powered NIDS.

Implements strict test-set leakage prevention, infinite/NaN handling,
categorical encoding, robust scaling, class balancing (train split only),
and artifact persistence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

from src.config import config
from src.logger import logger


class PreprocessingPipeline:
    """End-to-end preprocessing pipeline with fitted transformers and leakage isolation."""

    def __init__(self, scaler_type: str = "robust", random_seed: Optional[int] = None):
        self.scaler_type = scaler_type
        self.random_seed = random_seed or config.random_seed
        self.scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns: List[str] = []
        self.imputation_values: Dict[str, float] = {}
        self.is_fitted: bool = False
        self.classes_: np.ndarray = np.array([])

    def clean_infinite_and_nan(
        self, df: pd.DataFrame, is_training: bool = False
    ) -> pd.DataFrame:
        """Replace inf, -inf, and NaNs using fitted training statistics."""
        cleaned = df.copy()
        
        numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            # Replace infinities with NaN first
            cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)

            if is_training:
                # Compute median on finite values
                valid_median = float(cleaned[col].dropna().median())
                if np.isnan(valid_median):
                    valid_median = 0.0
                self.imputation_values[col] = valid_median

            # Impute missing with learned training median
            fill_val = self.imputation_values.get(col, 0.0)
            cleaned[col] = cleaned[col].fillna(fill_val)

        return cleaned

    def fit(self, X_train: pd.DataFrame, y_multiclass: Optional[pd.Series] = None) -> PreprocessingPipeline:
        """Fit imputation, scaling, and multiclass label encoder on training split ONLY."""
        logger.info(f"Fitting preprocessing pipeline on training data ({X_train.shape[0]} samples)...")
        
        # 1. Clean and store imputation values
        X_clean = self.clean_infinite_and_nan(X_train, is_training=True)
        
        # 2. Store exact feature columns
        self.feature_columns = X_clean.columns.tolist()
        
        # 3. Fit scaler
        self.scaler.fit(X_clean.values)

        # 4. Fit multiclass label encoder if provided
        if y_multiclass is not None:
            self.label_encoder.fit(y_multiclass)
            self.classes_ = self.label_encoder.classes_
            logger.info(f"Fitted multiclass categories: {list(self.classes_)}")

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform input features using fitted training statistics without refitting."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessing pipeline must be fitted before calling transform.")

        # Deduplicate columns if any duplicate column names exist in input
        if X.columns.duplicated().any():
            X = X.loc[:, ~X.columns.duplicated(keep="first")]

        # Ensure all required features are present
        X_aligned = pd.DataFrame(index=X.index)
        for col in self.feature_columns:
            if col in X.columns:
                val = X[col]
                if isinstance(val, pd.DataFrame):
                    val = val.iloc[:, 0]
                X_aligned[col] = val
            else:
                X_aligned[col] = self.imputation_values.get(col, 0.0)

        # Impute using saved train medians
        X_clean = self.clean_infinite_and_nan(X_aligned, is_training=False)

        # Scale
        return self.scaler.transform(X_clean[self.feature_columns].values)

    def fit_transform(
        self, X_train: pd.DataFrame, y_multiclass: Optional[pd.Series] = None
    ) -> np.ndarray:
        """Fit and transform training set."""
        return self.fit(X_train, y_multiclass).transform(X_train)

    def encode_labels(self, y_series: pd.Series) -> np.ndarray:
        """Encode multiclass labels into integer indices."""
        if not self.is_fitted or not hasattr(self.label_encoder, "classes_"):
            raise RuntimeError("Label encoder has not been fitted.")
        return self.label_encoder.transform(y_series)

    def decode_labels(self, y_encoded: np.ndarray) -> np.ndarray:
        """Decode integer indices back to attack class names."""
        try:
            return self.label_encoder.inverse_transform(y_encoded)
        except ValueError:
            # Clamp unknown indices to nearest valid class
            valid_max = len(self.label_encoder.classes_) - 1
            clamped = np.clip(y_encoded, 0, valid_max)
            return self.label_encoder.inverse_transform(clamped)

    def save(self, output_path: Optional[Union[str, Path]] = None) -> Path:
        """Persist fitted pipeline to disk."""
        target_path = Path(output_path) if output_path else (config.model_dir / "preprocessing_pipeline_v1.pkl")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)
        logger.info(f"Saved preprocessing pipeline to: {target_path}")
        return target_path

    @classmethod
    def load(cls, input_path: Optional[Union[str, Path]] = None) -> PreprocessingPipeline:
        """Load fitted pipeline from disk."""
        target_path = Path(input_path) if input_path else (config.model_dir / "preprocessing_pipeline_v1.pkl")
        if not target_path.exists():
            raise FileNotFoundError(f"Preprocessing pipeline file not found at: {target_path}")
        pipeline = joblib.load(target_path)
        logger.info(f"Loaded preprocessing pipeline from: {target_path}")
        return pipeline


def split_data_leakage_free(
    df: pd.DataFrame,
    target_col: str = "is_attack",
    multiclass_col: str = "attack_category",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series,
    pd.Series, pd.Series, pd.Series,
]:
    """Split dataset into Train, Validation, and Test splits with stratification.

    Ensures zero leakage:
    - Train (70%): Used to fit transformers and train models.
    - Validation (15%): Used for hyperparameter tuning, model comparison, and threshold selection.
    - Test (15%): Held-out split evaluated once on the active model.
    """
    stratify_target = df[multiclass_col] if multiclass_col in df.columns else df[target_col]

    # First split off test set (15%)
    X_train_val, X_test, strat_train_val, strat_test = train_test_split(
        df,
        stratify_target,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify_target,
    )

    # Relative validation fraction of remaining 85%: 0.15 / 0.85 ≈ 0.17647
    relative_val_size = val_size / (1.0 - test_size)
    strat_train_val_target = (
        X_train_val[multiclass_col] if multiclass_col in X_train_val.columns else X_train_val[target_col]
    )

    X_train, X_val, _, _ = train_test_split(
        X_train_val,
        strat_train_val_target,
        test_size=relative_val_size,
        random_state=random_seed,
        stratify=strat_train_val_target,
    )

    # Target series
    y_train_bin = X_train[target_col].astype(int)
    y_val_bin = X_val[target_col].astype(int)
    y_test_bin = X_test[target_col].astype(int)

    y_train_multi = X_train[multiclass_col] if multiclass_col in X_train.columns else y_train_bin.astype(str)
    y_val_multi = X_val[multiclass_col] if multiclass_col in X_val.columns else y_val_bin.astype(str)
    y_test_multi = X_test[multiclass_col] if multiclass_col in X_test.columns else y_test_bin.astype(str)

    # Features (drop targets if present)
    cols_to_drop = [c for c in [target_col, multiclass_col, "label", "attack_category", "is_attack"] if c in df.columns]
    X_train_feat = X_train.drop(columns=cols_to_drop)
    X_val_feat = X_val.drop(columns=cols_to_drop)
    X_test_feat = X_test.drop(columns=cols_to_drop)

    logger.info(
        f"Leakage-free dataset split complete => "
        f"Train: {len(X_train_feat)} (70%), Val: {len(X_val_feat)} (15%), Test: {len(X_test_feat)} (15%)"
    )

    return (
        X_train_feat,
        X_val_feat,
        X_test_feat,
        y_train_bin,
        y_val_bin,
        y_test_bin,
        y_train_multi,
        y_val_multi,
        y_test_multi,
    )
