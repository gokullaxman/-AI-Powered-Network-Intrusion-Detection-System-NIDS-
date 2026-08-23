"""Computes feature attributions for model predictions using SHAP."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import shap
from sklearn.neural_network import MLPClassifier

from src.config import config
from src.logger import logger


class XAIExplainer:
    """Generates feature attributions for model predictions."""

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        background_samples: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.feature_names = feature_names
        self.background_samples = background_samples
        self.explainer: Optional[Any] = None
        self._init_explainer()

    def _init_explainer(self) -> None:
        """Initialize appropriate SHAP or surrogate explainer."""
        try:
            # TreeExplainer for Tree-based models (Random Forest, XGBoost, Decision Tree)
            if hasattr(self.model, "estimators_") or hasattr(self.model, "get_booster"):
                self.explainer = shap.TreeExplainer(self.model)
                logger.info("Initialized SHAP TreeExplainer.")
            elif isinstance(self.model, MLPClassifier):
                if self.background_samples is not None and len(self.background_samples) > 0:
                    bg = self.background_samples[: min(50, len(self.background_samples))]
                    self.explainer = shap.KernelExplainer(self.model.predict_proba, bg)
                    logger.info("Initialized SHAP KernelExplainer for MLP.")
                else:
                    self.explainer = None
            elif self.background_samples is not None and len(self.background_samples) > 0:
                # KernelExplainer fallback
                bg = self.background_samples[: min(50, len(self.background_samples))]
                if hasattr(self.model, "predict_proba"):
                    self.explainer = shap.KernelExplainer(self.model.predict_proba, bg)
                else:
                    self.explainer = shap.KernelExplainer(self.model.predict, bg)
                logger.info("Initialized SHAP KernelExplainer.")
            else:
                self.explainer = None
                logger.info("No background data provided; using tree-based importance fallback.")
        except Exception as exc:
            logger.warning(f"Failed to initialize SHAP explainer: {exc}. Falling back to feature importance.")
            self.explainer = None

    def explain_instance(
        self,
        sample_vector: np.ndarray,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Compute local feature attribution explanation for a single flow sample."""
        if sample_vector.ndim == 1:
            sample_vector = sample_vector.reshape(1, -1)

        raw_attributions: Dict[str, float] = {}

        if self.explainer is not None:
            try:
                shap_values = self.explainer.shap_values(sample_vector)
                
                # Format handling for TreeExplainer binary/multiclass output
                if isinstance(shap_values, list):
                    # Multiclass or binary with 2 arrays -> take positive class (index 1)
                    vals = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                elif isinstance(shap_values, np.ndarray):
                    if shap_values.ndim == 3:  # (samples, features, classes)
                        vals = shap_values[0, :, 1] if shap_values.shape[2] > 1 else shap_values[0, :, 0]
                    else:
                        vals = shap_values[0]
                else:
                    vals = np.array(shap_values)[0]

                raw_attributions = {
                    feat: float(val) for feat, val in zip(self.feature_names, vals)
                }
            except Exception as exc:
                logger.warning(f"SHAP attribution computation failed: {exc}. Using surrogate attribution.")
                raw_attributions = self._surrogate_attribution(sample_vector[0])
        else:
            raw_attributions = self._surrogate_attribution(sample_vector[0])

        # Rank features by absolute magnitude
        sorted_feats = sorted(
            raw_attributions.items(), key=lambda item: abs(item[1]), reverse=True
        )[:top_k]

        top_contributors = []
        for rank, (fname, weight) in enumerate(sorted_feats, start=1):
            feat_idx = self.feature_names.index(fname) if fname in self.feature_names else -1
            fval = float(sample_vector[0, feat_idx]) if feat_idx >= 0 else 0.0
            
            top_contributors.append({
                "rank": rank,
                "feature": fname,
                "attribution_weight": round(weight, 4),
                "feature_value": round(fval, 4),
                "direction": "positive" if weight > 0 else ("negative" if weight < 0 else "neutral"),
            })

        return {
            "method": "SHAP" if self.explainer is not None else "FeatureImportance_Surrogate",
            "top_contributing_features": top_contributors,
            "all_attributions": {k: round(v, 4) for k, v in raw_attributions.items()},
            "disclaimer": (
                "Model-derived feature attributions indicate input variables that "
                "mathematically drove this prediction score; they are not causal claims "
                "regarding attacker intent."
            ),
        }

    def _surrogate_attribution(self, sample_1d: np.ndarray) -> Dict[str, float]:
        """Fallback surrogate attribution based on tree importances multiplied by sample feature value."""
        attributions = {}
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            for i, feat in enumerate(self.feature_names):
                val = sample_1d[i] if i < len(sample_1d) else 0.0
                imp = importances[i] if i < len(importances) else 0.0
                attributions[feat] = float(val * imp)
        elif hasattr(self.model, "coef_"):
            coefs = self.model.coef_[0] if self.model.coef_.ndim > 1 else self.model.coef_
            for i, feat in enumerate(self.feature_names):
                val = sample_1d[i] if i < len(sample_1d) else 0.0
                c = coefs[i] if i < len(coefs) else 0.0
                attributions[feat] = float(val * c)
        else:
            for i, feat in enumerate(self.feature_names):
                attributions[feat] = float(sample_1d[i]) if i < len(sample_1d) else 0.0

        return attributions
