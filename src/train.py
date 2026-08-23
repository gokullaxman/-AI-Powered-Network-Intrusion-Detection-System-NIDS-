"""Trains baseline, supervised, and anomaly detection models."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import json
import platform
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.anomaly_detector import AnomalyDetector
from src.config import config
from src.data_loader import NIDSDataLoader
from src.database import db
from src.evaluate import (
    calculate_binary_metrics,
    calculate_multiclass_metrics,
    generate_pr_curve_data,
    generate_roc_curve_data,
    save_evaluation_report,
)
from src.feature_engineering import FeatureEngineer
from src.feature_selection import FeatureSelector
from src.logger import logger
from src.preprocessing import PreprocessingPipeline, split_data_leakage_free


class _NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder converting numpy types to native Python types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class ModelTrainer:
    """Handles model training, validation evaluation, and model registration."""

    def __init__(self, random_seed: Optional[int] = None):
        self.random_seed = random_seed or config.random_seed
        self.data_loader = NIDSDataLoader()
        self.feature_engineer = FeatureEngineer()
        self.pipeline = PreprocessingPipeline(random_seed=self.random_seed)
        self.feature_selector = FeatureSelector(random_seed=self.random_seed)
        self.models: Dict[str, Any] = {}
        self.validation_metrics: Dict[str, Dict[str, Any]] = {}
        self.test_metrics: Dict[str, Any] = {}
        self.active_model_name: Optional[str] = None

    def prepare_data(
        self, nrows: Optional[int] = None
    ) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray,
        pd.DataFrame,
    ]:
        """Load, engineer, split, fit pipeline, and transform dataset."""
        logger.info("Starting data preparation for training...")
        
        # 1. Load data
        feat_df, meta_df = self.data_loader.load_and_prepare(nrows=nrows)
        
        # 2. Extract derived behavioral features
        engineered_df = self.feature_engineer.extract_derived_features(feat_df)
        
        # 3. Split data (Train: 70%, Val: 15%, Test: 15%)
        (
            X_train_raw,
            X_val_raw,
            X_test_raw,
            y_train_bin,
            y_val_bin,
            y_test_bin,
            y_train_multi,
            y_val_multi,
            y_test_multi,
        ) = split_data_leakage_free(
            engineered_df,
            target_col="is_attack",
            multiclass_col="attack_category",
            random_seed=self.random_seed,
        )

        # 4. Fit Preprocessing Pipeline ON TRAIN ONLY
        self.pipeline.fit(X_train_raw, y_multiclass=y_train_multi)
        self.pipeline.save()

        # 5. Transform all splits using fitted train statistics
        X_train_scaled = self.pipeline.transform(X_train_raw)
        X_val_scaled = self.pipeline.transform(X_val_raw)
        X_test_scaled = self.pipeline.transform(X_test_raw)

        # 6. Encode multiclass labels
        y_train_multi_enc = self.pipeline.encode_labels(y_train_multi)
        y_val_multi_enc = self.pipeline.encode_labels(y_val_multi)
        y_test_multi_enc = self.pipeline.encode_labels(y_test_multi)

        return (
            X_train_scaled,
            X_val_scaled,
            X_test_scaled,
            y_train_bin.values,
            y_val_bin.values,
            y_test_bin.values,
            y_train_multi_enc,
            y_val_multi_enc,
            y_test_multi_enc,
            X_train_raw,
        )

    def train_models(
        self,
        X_train: np.ndarray,
        y_train_bin: np.ndarray,
        X_val: np.ndarray,
        y_val_bin: np.ndarray,
        y_train_multi_enc: np.ndarray,
        y_val_multi_enc: np.ndarray,
    ) -> Dict[str, Any]:
        """Train baseline, classical ML, deep learning, and anomaly detection models."""
        logger.info("Training candidate intrusion detection models...")
        
        # 1. Baseline 1: Logistic Regression
        logger.info("Training Logistic Regression baseline...")
        lr = LogisticRegression(
            max_iter=1000,
            random_state=self.random_seed,
            class_weight="balanced",
        )
        lr.fit(X_train, y_train_bin)
        self.models["logistic_regression_v1"] = lr

        # 2. Baseline 2: Decision Tree
        logger.info("Training Decision Tree baseline...")
        dt = DecisionTreeClassifier(
            max_depth=12,
            random_state=self.random_seed,
            class_weight="balanced",
        )
        dt.fit(X_train, y_train_bin)
        self.models["decision_tree_v1"] = dt

        # 3. Main Model 1: Random Forest
        logger.info("Training Random Forest Classifier...")
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            random_state=self.random_seed,
            class_weight="balanced",
            n_jobs=-1,
        )
        rf.fit(X_train, y_train_bin)
        self.models["random_forest_v1"] = rf

        # 4. Main Model 2: XGBoost
        logger.info("Training XGBoost Classifier...")
        num_neg = (y_train_bin == 0).sum()
        num_pos = (y_train_bin == 1).sum()
        scale_pos = float(num_neg / max(num_pos, 1))
        
        xgb = XGBClassifier(
            n_estimators=120,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos,
            random_state=self.random_seed,
            eval_metric="logloss",
            n_jobs=-1,
        )
        xgb.fit(X_train, y_train_bin)
        self.models["xgboost_v1"] = xgb

        # 5. Deep Learning / MLP Model: Multi-Layer Perceptron
        logger.info("Training Multi-Layer Perceptron (MLP) Neural Network...")
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=300,
            random_state=self.random_seed,
            early_stopping=True,
        )
        mlp.fit(X_train, y_train_bin)
        self.models["mlp_v1"] = mlp

        # 6. Multiclass Classifier (for attack category routing)
        logger.info("Training Multiclass Attack Classifier...")
        xgb_multi = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=self.random_seed,
            eval_metric="mlogloss",
            n_jobs=-1,
        )
        xgb_multi.fit(X_train, y_train_multi_enc)
        self.models["multiclass_classifier_v1"] = xgb_multi

        # 7. Unsupervised Anomaly Detector (Trained on Benign only)
        logger.info("Training Unsupervised Anomaly Detector (Isolation Forest on Benign)...")
        benign_mask = (y_train_bin == 0)
        X_train_benign = X_train[benign_mask]
        
        anomaly_det = AnomalyDetector(
            model_type="isolation_forest",
            contamination=0.03,
            random_seed=self.random_seed,
        )
        anomaly_det.fit(X_train_benign)
        anomaly_det.save()
        self.models["anomaly_detector_v1"] = anomaly_det

        # Evaluate all supervised binary models on the VALIDATION set for model selection
        logger.info("Evaluating all models on the VALIDATION split...")
        for name, model in self.models.items():
            if name in {"multiclass_classifier_v1", "anomaly_detector_v1"}:
                continue
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
            metrics = calculate_binary_metrics(y_val_bin, y_pred, y_proba)
            
            # ROC & PR curves for validation visualization
            if y_proba is not None:
                metrics["roc_curve"] = generate_roc_curve_data(y_val_bin, y_proba)
                metrics["pr_curve"] = generate_pr_curve_data(y_val_bin, y_proba)

            self.validation_metrics[name] = metrics
            logger.info(
                f"Model [{name}] Validation => Accuracy: {metrics['accuracy']:.4f}, "
                f"Recall (Detection Rate): {metrics['detection_rate']:.4f}, "
                f"FPR: {metrics['fpr']:.4f}, F1: {metrics['f1_score']:.4f}"
            )

        # Evaluate multiclass classifier on validation split
        y_val_multi_pred = xgb_multi.predict(X_val)
        multi_metrics = calculate_multiclass_metrics(
            y_val_multi_enc,
            y_val_multi_pred,
            class_names=list(self.pipeline.classes_),
        )
        self.validation_metrics["multiclass_classifier_v1"] = multi_metrics

        return self.validation_metrics

    def select_and_save_active_model(
        self,
        X_test: np.ndarray,
        y_test_bin: np.ndarray,
        max_acceptable_fpr: float = 0.05,
    ) -> str:
        """Select best model based on validation Detection Rate subject to FPR <= threshold.

        Then evaluate that active model once on the held-out test split.
        """
        candidate_models = [
            k for k in self.validation_metrics.keys()
            if k not in {"multiclass_classifier_v1", "anomaly_detector_v1"}
        ]

        best_model = None
        best_recall = -1.0
        best_f1 = -1.0

        for m_name in candidate_models:
            m_metrics = self.validation_metrics[m_name]
            fpr = m_metrics.get("fpr", 1.0)
            recall = m_metrics.get("detection_rate", 0.0)
            f1 = m_metrics.get("f1_score", 0.0)

            # Selection criterion: highest recall subject to FPR constraint
            if fpr <= max_acceptable_fpr:
                if recall > best_recall or (recall == best_recall and f1 > best_f1):
                    best_recall = recall
                    best_f1 = f1
                    best_model = m_name

        # Fallback if no model met strict FPR threshold
        if not best_model:
            best_model = max(candidate_models, key=lambda k: self.validation_metrics[k]["f1_score"])

        self.active_model_name = best_model
        logger.info(f"Selected Active Model: [{best_model}] based on validation benchmarking.")

        # Persist all models to models/
        config.model_dir.mkdir(parents=True, exist_ok=True)
        registry = {}

        for m_name, model in self.models.items():
            model_file = config.model_dir / f"{m_name}.pkl"
            if m_name != "anomaly_detector_v1":
                joblib.dump(model, model_file)

            is_active = (m_name == best_model)
            val_m = self.validation_metrics.get(m_name, {})
            
            # Register in Database
            db.register_model(
                name=m_name.split("_v")[0].replace("_", " ").title(),
                version=m_name,
                dataset="CICIDS2017",
                accuracy=val_m.get("accuracy", 0.0),
                precision=val_m.get("precision", 0.0),
                recall=val_m.get("detection_rate", val_m.get("recall", 0.0)),
                f1_score=val_m.get("f1_score", val_m.get("macro_f1", 0.0)),
                is_active=is_active,
            )

            registry[m_name] = {
                "name": m_name,
                "file": str(model_file.name),
                "is_active": is_active,
                "trained_at": datetime.utcnow().isoformat(),
                "random_seed": self.random_seed,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "validation_metrics": {
                    k: v for k, v in val_m.items() if k not in {"roc_curve", "pr_curve", "confusion_matrix"}
                },
            }

        # Save model_registry.json
        registry_path = config.model_dir / "model_registry.json"
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, cls=_NumpyEncoder)

        # Single Held-out Test Set Evaluation for the Active Model
        active_clf = self.models[best_model]
        y_test_pred = active_clf.predict(X_test)
        y_test_proba = active_clf.predict_proba(X_test)[:, 1] if hasattr(active_clf, "predict_proba") else None
        
        self.test_metrics = calculate_binary_metrics(y_test_bin, y_test_pred, y_test_proba)
        logger.info(
            f"FINAL HELD-OUT TEST SCORE for [{best_model}] => "
            f"Accuracy: {self.test_metrics['accuracy']:.4f}, "
            f"Detection Rate: {self.test_metrics['detection_rate']:.4f}, "
            f"FPR: {self.test_metrics['fpr']:.4f}, F1: {self.test_metrics['f1_score']:.4f}"
        )

        # Save active_model.json pointer
        active_info = {
            "model": best_model,
            "file": f"{best_model}.pkl",
            "trained_at": datetime.utcnow().isoformat(),
            "random_seed": self.random_seed,
            "classes": list(self.pipeline.classes_),
            "validation_metrics": self.validation_metrics.get(best_model, {}),
            "test_metrics": self.test_metrics,
        }
        active_path = config.model_dir / "active_model.json"
        with open(active_path, "w", encoding="utf-8") as f:
            json.dump(active_info, f, indent=2, cls=_NumpyEncoder)

        # Save full benchmark report
        save_evaluation_report({
            "active_model": best_model,
            "validation_benchmarks": self.validation_metrics,
            "final_test_metrics": self.test_metrics,
            "class_names": list(self.pipeline.classes_),
        })

        return best_model

    def run_full_training_pipeline(self, nrows: Optional[int] = None) -> Dict[str, Any]:
        """Execute complete training, benchmarking, and registration workflow."""
        (
            X_train,
            X_val,
            X_test,
            y_train_bin,
            y_val_bin,
            y_test_bin,
            y_train_multi,
            y_val_multi,
            y_test_multi,
            X_train_raw,
        ) = self.prepare_data(nrows=nrows)

        self.train_models(
            X_train=X_train,
            y_train_bin=y_train_bin,
            X_val=X_val,
            y_val_bin=y_val_bin,
            y_train_multi_enc=y_train_multi,
            y_val_multi_enc=y_val_multi,
        )

        best_model = self.select_and_save_active_model(X_test, y_test_bin)
        return {
            "active_model": self.active_model_name or best_model,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
        }


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run_full_training_pipeline()
