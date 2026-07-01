"""
Step 4 — Hybrid ML Classifier
Combines CNN embedding vectors with OpenCV-extracted structural features,
then trains Random Forest and Gradient Boosting classifiers.

Pipeline:
  [CNN features (1536d)] + [OpenCV features (17d)]
          ↓
    StandardScaler + PCA (optional dim reduction)
          ↓
    Random Forest  AND  XGBoost (both trained, best selected)
          ↓
    3 outputs:
      1. health_class     (healthy / mild_damage / severe_damage / breakage)
      2. hairfall_risk    (low / medium / high)
      3. healthy_duration (regression, weeks)
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    mean_absolute_error, r2_score,
)
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from ml.dataset import CLASS_NAMES, RISK_MAP, DURATION_MAP, build_loaders
from ml.preprocessing import extract_all_features, get_feature_vector, FEATURE_DIM


# ── constants ─────────────────────────────────────────────────────────────────

RISK_LABELS    = ["low", "medium", "high"]
RISK_TO_IDX    = {r: i for i, r in enumerate(RISK_LABELS)}

CLASSIFIER_NAMES = ["random_forest", "xgboost"]


# ── feature assembly ──────────────────────────────────────────────────────────

def assemble_feature_matrix(
    cnn_features:   np.ndarray,   # (N, cnn_dim)
    opencv_features: np.ndarray,  # (N, FEATURE_DIM)
) -> np.ndarray:
    """
    Concatenates CNN and OpenCV feature vectors.
    Returns: (N, cnn_dim + FEATURE_DIM)
    """
    assert cnn_features.shape[0] == opencv_features.shape[0], (
        f"Sample count mismatch: CNN={cnn_features.shape[0]}, "
        f"OpenCV={opencv_features.shape[0]}"
    )
    return np.hstack([cnn_features, opencv_features])


def build_feature_dataset(
    data_dir: str,
    cnn_model,                     # HairCNN instance
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Iterates over the full dataset, extracts CNN + OpenCV features for every image.

    Returns:
        X        : (N, total_feat_dim) combined feature matrix
        y_class  : (N,) int class labels
        y_risk   : (N,) int risk labels
        y_dur    : (N,) float duration labels (weeks)

    NOTE: This is compute-heavy. Run once and cache results to disk.
    """
    import torch
    from torch.utils.data import DataLoader
    from ml.dataset import HairDataset
    from ml.cnn_extractor import extract_cnn_features_batch

    full_ds = HairDataset(data_dir, split="train")
    loader  = DataLoader(full_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    # CNN features
    print("Extracting CNN features...")
    cnn_feats, y_class = extract_cnn_features_batch(cnn_model, loader)

    # OpenCV features (per-image, slower)
    print("Extracting OpenCV features...")
    opencv_feats = []
    for sample in full_ds.samples:
        feats_dict = extract_all_features(sample["path"])
        opencv_feats.append(get_feature_vector(feats_dict))
    opencv_feats = np.vstack(opencv_feats)

    X = assemble_feature_matrix(cnn_feats, opencv_feats)

    # Risk and duration labels from class names
    y_risk = np.array([
        RISK_TO_IDX[RISK_MAP[CLASS_NAMES[int(c)]]] for c in y_class
    ], dtype=np.int64)
    y_dur = np.array([
        DURATION_MAP[CLASS_NAMES[int(c)]] for c in y_class
    ], dtype=np.float32)

    return X, y_class.astype(np.int64), y_risk, y_dur


def cache_features(X, y_class, y_risk, y_dur, save_dir: str):
    """Save extracted features to disk to avoid recomputing."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    np.save(f"{save_dir}/X.npy",       X)
    np.save(f"{save_dir}/y_class.npy", y_class)
    np.save(f"{save_dir}/y_risk.npy",  y_risk)
    np.save(f"{save_dir}/y_dur.npy",   y_dur)
    print(f"Features cached to {save_dir}/")


def load_cached_features(save_dir: str):
    """Load previously cached features."""
    return (
        np.load(f"{save_dir}/X.npy"),
        np.load(f"{save_dir}/y_class.npy"),
        np.load(f"{save_dir}/y_risk.npy"),
        np.load(f"{save_dir}/y_dur.npy"),
    )


# ── model definitions ─────────────────────────────────────────────────────────

def _make_rf_classifier() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=0.95, random_state=42)),
        ("clf",    CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=300, max_depth=None,
                min_samples_leaf=2, class_weight="balanced",
                random_state=42, n_jobs=-1,
            ),
            method="isotonic", cv=3,
        )),
    ])


def _make_xgb_classifier(n_classes: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            objective="multi:softprob",
            num_class=n_classes,
            random_state=42, n_jobs=-1,
        )),
    ])


def _make_rf_regressor() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("reg", RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        )),
    ])


def _make_xgb_regressor() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("reg", xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1,
        )),
    ])


# ── cross-validation evaluation ───────────────────────────────────────────────

def cross_validate_classifier(
    pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    task_name: str = "",
) -> Dict:
    """5-fold stratified cross-validation with accuracy + ROC-AUC."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline, X, y,
        cv=cv,
        scoring=["accuracy", "roc_auc_ovr_weighted"],
        n_jobs=-1,
        return_train_score=True,
    )
    result = {
        "task":           task_name,
        "val_accuracy":   float(scores["test_accuracy"].mean()),
        "val_accuracy_std": float(scores["test_accuracy"].std()),
        "val_roc_auc":    float(scores["test_roc_auc_ovr_weighted"].mean()),
        "val_roc_auc_std": float(scores["test_roc_auc_ovr_weighted"].std()),
    }
    print(f"  [{task_name}] acc={result['val_accuracy']:.3f}±{result['val_accuracy_std']:.3f}  "
          f"AUC={result['val_roc_auc']:.4f}±{result['val_roc_auc_std']:.4f}")
    return result


# ── full training ─────────────────────────────────────────────────────────────

def train_hybrid_classifier(
    X: np.ndarray,
    y_class: np.ndarray,
    y_risk: np.ndarray,
    y_dur: np.ndarray,
    save_dir: str = "models",
    n_cv_splits: int = 5,
) -> Dict:
    """
    Trains all ML models (RF + XGBoost) for all three tasks:
      1. Health class classification
      2. Hairfall risk classification
      3. Healthy duration regression

    Selects best model per task based on cross-validation AUC.
    Saves all models and evaluation metrics to save_dir.

    Returns:
        results dict with CV metrics and paths to saved models
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    results = {}

    # ── Task 1: health class ──────────────────────────────────────────────────
    print("\n[Task 1] Health class classification")
    rf_class  = _make_rf_classifier()
    xgb_class = _make_xgb_classifier(n_classes=len(CLASS_NAMES))

    cv_rf  = cross_validate_classifier(rf_class,  X, y_class, n_cv_splits, "RF-health")
    cv_xgb = cross_validate_classifier(xgb_class, X, y_class, n_cv_splits, "XGB-health")

    best_class_model = rf_class if cv_rf["val_roc_auc"] >= cv_xgb["val_roc_auc"] else xgb_class
    best_class_name  = "RF" if cv_rf["val_roc_auc"] >= cv_xgb["val_roc_auc"] else "XGB"
    best_class_model.fit(X, y_class)

    path_class = f"{save_dir}/classifier_health.pkl"
    with open(path_class, "wb") as f:
        pickle.dump(best_class_model, f)
    print(f"  Best: {best_class_name} → saved to {path_class}")
    results["health_class"] = {**cv_rf, "best": best_class_name,
                                "model_path": path_class}

    # ── Task 2: hairfall risk ─────────────────────────────────────────────────
    print("\n[Task 2] Hairfall risk classification")
    rf_risk  = _make_rf_classifier()
    xgb_risk = _make_xgb_classifier(n_classes=len(RISK_LABELS))

    cv_rf_r  = cross_validate_classifier(rf_risk,  X, y_risk, n_cv_splits, "RF-risk")
    cv_xgb_r = cross_validate_classifier(xgb_risk, X, y_risk, n_cv_splits, "XGB-risk")

    best_risk_model = rf_risk if cv_rf_r["val_roc_auc"] >= cv_xgb_r["val_roc_auc"] else xgb_risk
    best_risk_name  = "RF" if cv_rf_r["val_roc_auc"] >= cv_xgb_r["val_roc_auc"] else "XGB"
    best_risk_model.fit(X, y_risk)

    path_risk = f"{save_dir}/classifier_risk.pkl"
    with open(path_risk, "wb") as f:
        pickle.dump(best_risk_model, f)
    print(f"  Best: {best_risk_name} → saved to {path_risk}")
    results["hairfall_risk"] = {**cv_rf_r, "best": best_risk_name,
                                 "model_path": path_risk}

    # ── Task 3: duration regression ───────────────────────────────────────────
    print("\n[Task 3] Healthy duration regression")
    rf_dur  = _make_rf_regressor()
    xgb_dur = _make_xgb_regressor()

    from sklearn.model_selection import cross_val_score, KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    mae_rf  = -cross_val_score(rf_dur,  X, y_dur, cv=kf, scoring="neg_mean_absolute_error").mean()
    mae_xgb = -cross_val_score(xgb_dur, X, y_dur, cv=kf, scoring="neg_mean_absolute_error").mean()
    print(f"  RF  MAE: {mae_rf:.2f} weeks")
    print(f"  XGB MAE: {mae_xgb:.2f} weeks")

    best_dur_model = rf_dur if mae_rf <= mae_xgb else xgb_dur
    best_dur_name  = "RF" if mae_rf <= mae_xgb else "XGB"
    best_dur_model.fit(X, y_dur)

    path_dur = f"{save_dir}/regressor_duration.pkl"
    with open(path_dur, "wb") as f:
        pickle.dump(best_dur_model, f)
    print(f"  Best: {best_dur_name} → saved to {path_dur}")
    results["healthy_duration"] = {
        "mae_rf": round(mae_rf, 3), "mae_xgb": round(mae_xgb, 3),
        "best": best_dur_name, "model_path": path_dur,
    }

    # Save results JSON
    with open(f"{save_dir}/ml_cv_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll models saved to {save_dir}/")
    return results


# ── inference ─────────────────────────────────────────────────────────────────

class HybridPredictor:
    """
    Loads saved ML models and provides a single predict() method
    for use in the Streamlit dashboard.

    Usage:
        predictor = HybridPredictor.load("models/")
        result    = predictor.predict(cnn_feat_vec, opencv_feat_vec)
    """

    def __init__(
        self,
        health_clf,
        risk_clf,
        duration_reg,
    ):
        self.health_clf   = health_clf
        self.risk_clf     = risk_clf
        self.duration_reg = duration_reg

    @classmethod
    def load(cls, model_dir: str) -> "HybridPredictor":
        def _load(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        return cls(
            health_clf   = _load(f"{model_dir}/classifier_health.pkl"),
            risk_clf     = _load(f"{model_dir}/classifier_risk.pkl"),
            duration_reg = _load(f"{model_dir}/regressor_duration.pkl"),
        )

    def predict(
        self,
        cnn_features: np.ndarray,     # (cnn_dim,) or (1, cnn_dim)
        opencv_features: np.ndarray,  # (FEATURE_DIM,) or (1, FEATURE_DIM)
    ) -> Dict:
        """
        Full prediction for a single image.

        Returns dict with:
            health_class    : predicted class name
            health_probs    : probability per class
            hairfall_risk   : predicted risk level
            risk_probs      : probability per risk level
            healthy_duration: predicted weeks
            confidence      : max class probability
        """
        # Ensure 2D
        cnn_f = np.atleast_2d(cnn_features)
        ocv_f = np.atleast_2d(opencv_features)
        X     = assemble_feature_matrix(cnn_f, ocv_f)

        # Health class
        health_probs  = self.health_clf.predict_proba(X)[0]
        health_idx    = int(health_probs.argmax())
        health_class  = CLASS_NAMES[health_idx]

        # Risk
        risk_probs    = self.risk_clf.predict_proba(X)[0]
        risk_idx      = int(risk_probs.argmax())
        hairfall_risk = RISK_LABELS[risk_idx]

        # Duration
        duration = float(self.duration_reg.predict(X)[0])
        duration = max(1.0, round(duration, 1))

        return {
            "health_class":      health_class,
            "health_probs":      {CLASS_NAMES[i]: round(float(p), 4)
                                  for i, p in enumerate(health_probs)},
            "hairfall_risk":     hairfall_risk,
            "risk_probs":        {RISK_LABELS[i]: round(float(p), 4)
                                  for i, p in enumerate(risk_probs)},
            "healthy_duration":  duration,
            "confidence":        round(float(health_probs.max()), 4),
        }


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Usage:
        # Train from cached features:
        python models/hybrid_classifier.py --features outputs/features --save models

        # Requires: outputs/features/{X,y_class,y_risk,y_dur}.npy
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="outputs/features")
    parser.add_argument("--save",     default="models")
    args = parser.parse_args()

    X, y_class, y_risk, y_dur = load_cached_features(args.features)
    print(f"Loaded feature matrix: {X.shape}")
    train_hybrid_classifier(X, y_class, y_risk, y_dur, save_dir=args.save)
