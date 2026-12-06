"""
model_pipeline.py — Stage 2: Model Training, Calibration & Evaluation

Trains a scikit-learn Logistic Regression classifier on the synthetic survey data, applies
probability calibration (Platt Scaling or Isotonic Regression via
``CalibratedClassifierCV``), and reports standard evaluation metrics.

Responsible-AI note
───────────────────
The model is trained on **synthetic data only**.  Performance metrics
reported here reflect the artificial distribution and must NOT be cited
as evidence of real-world accuracy.  Calibrated probabilities are
*confidence estimates*, not diagnoses.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import config as cfg

logger = logging.getLogger(__name__)

# Feature column order (must be consistent everywhere)
FEATURE_COLS = list(cfg.FEATURE_RANGES.keys())
TARGET_COL = "needs_support"


def split_data(
    df: pd.DataFrame,
    test_size: float = cfg.TEST_SIZE,
    seed: int = cfg.RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y,
    )
    logger.info(
        "Split: train=%d  test=%d  |  support=1 rate: train=%.1f%% test=%.1f%%",
        len(X_train), len(X_test),
        y_train.mean() * 100, y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


def get_base_classifier() -> Tuple[LogisticRegression, str]:
    """
    Return the primary scikit-learn Logistic Regression classifier.
    """
    clf = LogisticRegression(**cfg.LOGISTIC_REGRESSION_PARAMS)
    return clf, "Logistic Regression (Scikit-Learn)"


def train_calibrated_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    calibration_method: str = cfg.CALIBRATION_METHOD,
) -> Tuple[CalibratedClassifierCV, LogisticRegression]:
    """
    Train a scikit-learn Logistic Regression classifier and wrap it in a calibration layer.

    Returns
    -------
    calibrated_model : CalibratedClassifierCV
        The calibrated wrapper (use ``.predict_proba()`` for calibrated
        confidence scores).
    base_model : LogisticRegression
        The raw Logistic Regression estimator (used for SHAP's LinearExplainer).
    """
    base_model, model_name = get_base_classifier()
    base_model.fit(X_train, y_train)
    logger.info("Base %s model trained.", model_name)

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method=calibration_method,
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)
    logger.info("Calibration layer applied  |  method=%s", calibration_method)

    return calibrated_model, base_model


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    label: str = "Model",
) -> Dict[str, float]:
    """
    Evaluate a model on the test set and return key metrics.

    Parameters
    ----------
    model : estimator
        Any sklearn-compatible estimator with ``predict`` and ``predict_proba``.
    X_test, y_test : array-like
        Hold-out data.
    label : str
        Human-readable model name for logging.

    Returns
    -------
    dict
        Dictionary of metric_name → value.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":    accuracy_score(y_test, y_pred),
        "roc_auc":     roc_auc_score(y_test, y_prob),
        "brier_score": brier_score_loss(y_test, y_prob),
        "log_loss":    log_loss(y_test, y_prob),
    }

    logger.info(
        "[%s] accuracy=%.3f  AUC=%.3f  Brier=%.4f  LogLoss=%.4f",
        label, metrics["accuracy"], metrics["roc_auc"],
        metrics["brier_score"], metrics["log_loss"],
    )
    logger.info("\n%s", classification_report(y_test, y_pred, digits=3))

    return metrics


def get_calibration_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (fraction_of_positives, mean_predicted_value) arrays."""
    y_prob = model.predict_proba(X_test)[:, 1]
    fraction_pos, mean_pred = calibration_curve(
        y_test, y_prob, n_bins=n_bins, strategy="uniform",
    )
    return fraction_pos, mean_pred


def save_models(
    calibrated_model,
    base_model,
    directory: str = "artifacts",
) -> None:
    """Persist both models to disk."""
    path = Path(directory)
    path.mkdir(exist_ok=True)
    with open(path / "calibrated_model.pkl", "wb") as f:
        pickle.dump(calibrated_model, f)
    with open(path / "base_model.pkl", "wb") as f:
        pickle.dump(base_model, f)
    logger.info("Models saved → %s/", directory)


def load_models(
    directory: str = "artifacts",
) -> Tuple:
    """Load persisted models."""
    path = Path(directory)
    with open(path / "calibrated_model.pkl", "rb") as f:
        calibrated_model = pickle.load(f)
    with open(path / "base_model.pkl", "rb") as f:
        base_model = pickle.load(f)
    return calibrated_model, base_model


# ──────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_engine import generate_synthetic_data

    df = generate_synthetic_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cal_model, base_model = train_calibrated_model(X_train, y_train)

    print("\n── Base (uncalibrated) ──")
    evaluate_model(base_model, X_test, y_test, label="LogisticRegression-raw")

    print("\n── Calibrated ──")
    evaluate_model(cal_model, X_test, y_test, label="LogisticRegression-calibrated")

    save_models(cal_model, base_model)
