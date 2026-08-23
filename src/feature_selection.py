"""Feature Selection module for AI-Powered NIDS.

Implements feature importance ranking and dimensionality reduction
using ANOVA F-scores, Mutual Information, and Tree-based importance
to optimize real-time inference throughput without sacrificing recall.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

from src.config import config
from src.logger import logger


class FeatureSelector:
    """Selects top informative features for optimized model training and fast inference."""

    def __init__(
        self,
        method: str = "importance",  # "importance", "anova", "mutual_info"
        top_k: int = 25,
        random_seed: Optional[int] = None,
    ):
        self.method = method
        self.top_k = top_k
        self.random_seed = random_seed or config.random_seed
        self.selected_feature_names: List[str] = []
        self.feature_scores_: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]) -> FeatureSelector:
        """Fit feature selector on training split ONLY."""
        logger.info(f"Fitting FeatureSelector using method='{self.method}', top_k={self.top_k}...")
        
        feature_names = X.columns.tolist()
        num_features = len(feature_names)
        k = min(self.top_k, num_features)

        if self.method == "anova":
            selector = SelectKBest(score_func=f_classif, k=k)
            selector.fit(X.values, y)
            scores = selector.scores_
            # Replace NaNs
            scores = np.nan_to_num(scores, nan=0.0)
            self.feature_scores_ = dict(zip(feature_names, scores))
            top_indices = np.argsort(scores)[::-1][:k]
            self.selected_feature_names = [feature_names[i] for i in top_indices]

        elif self.method == "mutual_info":
            scores = mutual_info_classif(X.values, y, random_state=self.random_seed)
            self.feature_scores_ = dict(zip(feature_names, scores))
            top_indices = np.argsort(scores)[::-1][:k]
            self.selected_feature_names = [feature_names[i] for i in top_indices]

        else:  # Default: Tree-based feature importance
            rf = RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                random_state=self.random_seed,
                n_jobs=-1,
            )
            rf.fit(X.values, y)
            importances = rf.feature_importances_
            self.feature_scores_ = dict(zip(feature_names, importances))
            top_indices = np.argsort(importances)[::-1][:k]
            self.selected_feature_names = [feature_names[i] for i in top_indices]

        logger.info(f"Selected {len(self.selected_feature_names)} features: {self.selected_feature_names[:5]}...")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Filter dataframe to only include selected features."""
        if not self.selected_feature_names:
            logger.warning("FeatureSelector was not fitted or returned empty list. Using all features.")
            return X
        
        available_cols = [c for c in self.selected_feature_names if c in X.columns]
        return X[available_cols]

    def fit_transform(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]) -> pd.DataFrame:
        """Fit and transform training split."""
        return self.fit(X, y).transform(X)
