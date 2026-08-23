"""Runs binary and anomaly detection on a network flow and returns a result."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from src.anomaly_detector import AnomalyDetector
from src.config import config
from src.explainability import XAIExplainer
from src.feature_engineering import FeatureEngineer
from src.logger import logger
from src.preprocessing import PreprocessingPipeline


@dataclass
class DetectionResult:
    """Output structure for flow inspection results."""

    is_attack: bool
    attack_type: str
    confidence: float
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW, or NONE
    risk_level: str  # CRITICAL, HIGH, MEDIUM, LOW, BENIGN
    detection_source: str  # "SUPERVISED", "ANOMALY", "HYBRID", "BENIGN"
    anomaly_score: float
    supervised_confidence: float
    model_version: str
    feature_attributions: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calculate_alert_severity(
    attack_type: str,
    confidence: float,
    is_anomaly_only: bool = False,
) -> Tuple[str, str]:
    """Map model confidence and attack category to severity and risk level.

    - CRITICAL : confidence >= 0.90 AND attack_type in {DDoS, Botnet, Infiltration}
    - HIGH     : confidence >= 0.90 AND attack_type in {DoS, Brute Force}
    - HIGH     : 0.75 <= confidence < 0.90 AND attack_type in {DDoS, Botnet, Infiltration}
    - MEDIUM   : 0.75 <= confidence < 0.90 (all other attack types)
    - MEDIUM   : anomaly-detector flag with no confident classifier match
    - LOW      : 0.50 <= confidence < 0.75
    """
    atk = attack_type.strip()
    critical_attacks = {"DDoS", "Botnet", "Infiltration"}
    high_attacks = {"DoS", "Brute Force"}

    if is_anomaly_only:
        return "MEDIUM", "MEDIUM"

    if confidence >= 0.90:
        if atk in critical_attacks:
            return "CRITICAL", "CRITICAL"
        elif atk in high_attacks:
            return "HIGH", "HIGH"
        else:
            return "MEDIUM", "MEDIUM"
    elif 0.75 <= confidence < 0.90:
        if atk in critical_attacks:
            return "HIGH", "HIGH"
        else:
            return "MEDIUM", "MEDIUM"
    elif 0.50 <= confidence < 0.75:
        return "LOW", "LOW"
    else:
        return "LOW", "LOW"


class NIDSDetector:
    """Coordinates supervised and anomaly detection models for flow inspection."""

    def __init__(self, model_version: Optional[str] = None):
        self.model_version = model_version or config.active_model_version
        self.feature_engineer = FeatureEngineer()
        self.pipeline: Optional[PreprocessingPipeline] = None
        self.binary_model: Optional[Any] = None
        self.multiclass_model: Optional[Any] = None
        self.anomaly_detector: Optional[AnomalyDetector] = None
        self.explainer: Optional[XAIExplainer] = None
        self.background_samples: Optional[np.ndarray] = None
        self._load_active_models()

    @staticmethod
    def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace, replace special characters, lowercase, and deduplicate columns."""
        clean_cols = {}
        for col in df.columns:
            cleaned = str(col).strip().replace("/", "_per_").replace(" ", "_").replace("-", "_").lower()
            while "__" in cleaned:
                cleaned = cleaned.replace("__", "_")
            clean_cols[col] = cleaned
        renamed = df.rename(columns=clean_cols)
        return renamed.loc[:, ~renamed.columns.duplicated(keep="first")]

    def _load_active_models(self) -> None:
        """Load active binary model, multiclass classifier, anomaly detector, and pipeline."""
        try:
            # 1. Load Preprocessing Pipeline
            self.pipeline = PreprocessingPipeline.load()

            # 2. Check active model pointer
            active_info_path = config.model_dir / "active_model.json"
            if active_info_path.exists():
                with open(active_info_path, "r", encoding="utf-8") as f:
                    active_info = json.load(f)
                    active_name = active_info.get("model", self.model_version)
            else:
                active_name = self.model_version

            # 3. Load Binary Model
            bin_model_path = config.model_dir / f"{active_name}.pkl"
            if not bin_model_path.exists():
                # Fallback to random_forest or xgboost
                candidates = list(config.model_dir.glob("*_v1.pkl"))
                if candidates:
                    bin_model_path = candidates[0]
                    active_name = bin_model_path.stem
                else:
                    raise FileNotFoundError(f"No trained models found in {config.model_dir}")

            self.binary_model = joblib.load(bin_model_path)
            self.model_version = active_name
            logger.info(f"Loaded active binary classifier: {active_name}")

            # 4. Load Multiclass Model
            multi_model_path = config.model_dir / "multiclass_classifier_v1.pkl"
            if multi_model_path.exists():
                self.multiclass_model = joblib.load(multi_model_path)
                logger.info("Loaded multiclass attack classifier.")

            # 5. Load Anomaly Detector
            anomaly_path = config.model_dir / "anomaly_detector_v1.pkl"
            if anomaly_path.exists():
                self.anomaly_detector = AnomalyDetector.load(anomaly_path)
                logger.info("Loaded unsupervised anomaly detector.")

            # 6. Load background samples if available
            try:
                bg_path = config.model_dir / "background_samples.npy"
                if bg_path.exists():
                    self.background_samples = np.load(bg_path)
                elif config.dataset_path.exists() or config.fixture_dataset_path.exists():
                    from src.data_loader import NIDSDataLoader
                    loader = NIDSDataLoader()
                    raw_df = loader.load_raw_data(nrows=300)
                    std_df = loader.standardize_column_names(raw_df)
                    labeled_df = loader.standardize_labels(std_df)
                    feat_df, _ = loader.process_and_split_metadata(labeled_df)
                    benign_mask = (labeled_df["is_attack"] == 0) if "is_attack" in labeled_df.columns else pd.Series(True, index=feat_df.index)
                    benign_df = feat_df[benign_mask]
                    if not benign_df.empty:
                        df_engineered = self.feature_engineer.extract_derived_features(benign_df)
                        df_std = self._standardize_column_names(df_engineered)
                        self.background_samples = self.pipeline.transform(df_std)[:50]
                    else:
                        df_engineered = self.feature_engineer.extract_derived_features(feat_df)
                        df_std = self._standardize_column_names(df_engineered)
                        self.background_samples = self.pipeline.transform(df_std)[:50]
            except Exception as bg_exc:
                logger.debug(f"Could not load background samples for XAI: {bg_exc}")
                self.background_samples = None

            # 7. Initialize XAI Explainer
            if config.explainability_enabled and self.binary_model is not None:
                self.explainer = XAIExplainer(
                    model=self.binary_model,
                    feature_names=self.pipeline.feature_columns,
                    background_samples=self.background_samples,
                )

        except Exception as exc:
            logger.error(f"Error loading models for NIDSDetector: {exc}")
            raise

    def inspect_flow(
        self,
        flow_features: Union[Dict[str, Any], pd.DataFrame],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DetectionResult:
        """Inspect a single network flow or feature dict using parallel detection."""
        if self.pipeline is None or self.binary_model is None:
            raise RuntimeError("NIDSDetector is not properly initialized with trained models.")

        meta = metadata or {}

        # Convert dict to DataFrame if needed
        if isinstance(flow_features, dict):
            df = pd.DataFrame([flow_features])
        else:
            df = flow_features.copy()

        # Extract behavioral features if not already present
        if "packets_per_second" not in df.columns:
            df = self.feature_engineer.extract_derived_features(df)

        # Standardize column names before preprocessing
        df_std = self._standardize_column_names(df)

        # Preprocess features using saved pipeline
        X_scaled = self.pipeline.transform(df_std)

        # 1. Supervised Binary Classifier
        binary_pred = int(self.binary_model.predict(X_scaled)[0])
        if hasattr(self.binary_model, "predict_proba"):
            probas = self.binary_model.predict_proba(X_scaled)[0]
            bin_conf = float(probas[1] if binary_pred == 1 else probas[0])
            sup_attack_conf = float(probas[1])
        else:
            bin_conf = 0.95
            sup_attack_conf = 0.95 if binary_pred == 1 else 0.05

        # 2. Unsupervised Anomaly Detector
        is_anomaly = 0
        anomaly_score = 0.0
        if config.anomaly_detection_enabled and self.anomaly_detector is not None:
            anom_preds, anom_scores = self.anomaly_detector.predict(X_scaled)
            is_anomaly = int(anom_preds[0])
            anomaly_score = float(anom_scores[0])

        # Dual-branch decision: Is it non-benign?
        is_flagged = (binary_pred == 1) or (config.anomaly_detection_enabled and is_anomaly == 1)

        if not is_flagged:
            # Benign flow
            return DetectionResult(
                is_attack=False,
                attack_type="BENIGN",
                confidence=round(bin_conf, 4),
                severity="NONE",
                risk_level="BENIGN",
                detection_source="BENIGN",
                anomaly_score=round(anomaly_score, 4),
                supervised_confidence=round(sup_attack_conf, 4),
                model_version=self.model_version,
                metadata=meta,
            )

        # Non-benign: Determine attack classification
        detection_source = "HYBRID" if (binary_pred == 1 and is_anomaly == 1) else (
            "SUPERVISED" if binary_pred == 1 else "ANOMALY"
        )

        attack_type = "Attack"
        multiclass_conf = 0.0

        if self.multiclass_model is not None:
            multi_enc = int(self.multiclass_model.predict(X_scaled)[0])
            if hasattr(self.multiclass_model, "predict_proba"):
                m_probas = self.multiclass_model.predict_proba(X_scaled)[0]
                multiclass_conf = float(m_probas[multi_enc])
            else:
                multiclass_conf = 0.90

            decoded_label = self.pipeline.decode_labels(np.array([multi_enc]))[0]
            
            if decoded_label != "BENIGN":
                attack_type = str(decoded_label)
            elif is_anomaly == 1:
                attack_type = "Anomaly (Zero-Day/Unseen)"
            else:
                attack_type = "Suspicious Traffic"
        else:
            attack_type = "Attack" if binary_pred == 1 else "Anomaly (Zero-Day/Unseen)"

        # Aggregate overall confidence
        confidence = max(sup_attack_conf, multiclass_conf, anomaly_score if is_anomaly else 0.0)
        confidence = min(confidence, 0.999)

        if confidence < config.alert_threshold:
            # return BENIGN result, don't fire alert
            return DetectionResult(
                is_attack=False,
                attack_type="BENIGN",
                confidence=round(bin_conf, 4),
                severity="NONE",
                risk_level="BENIGN",
                detection_source="BENIGN",
                anomaly_score=round(anomaly_score, 4),
                supervised_confidence=round(sup_attack_conf, 4),
                model_version=self.model_version,
                metadata=meta,
            )

        # Severity & Risk Level
        is_anom_only = (detection_source == "ANOMALY" and attack_type.startswith("Anomaly"))
        severity, risk_level = calculate_alert_severity(
            attack_type=attack_type,
            confidence=confidence,
            is_anomaly_only=is_anom_only,
        )

        # Explainability Layer (XAI)
        attributions = None
        if config.explainability_enabled and self.explainer is not None:
            attributions = self.explainer.explain_instance(X_scaled[0], top_k=5)

        return DetectionResult(
            is_attack=True,
            attack_type=attack_type,
            confidence=round(confidence, 4),
            severity=severity,
            risk_level=risk_level,
            detection_source=detection_source,
            anomaly_score=round(anomaly_score, 4),
            supervised_confidence=round(sup_attack_conf, 4),
            model_version=self.model_version,
            feature_attributions=attributions,
            metadata=meta,
        )
