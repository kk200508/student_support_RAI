"""
shap_explainer.py — Stage 4a: Feature Attribution via SHAP

Computes SHAP values using ``shap.LinearExplainer`` for individual student
predictions, producing per-feature attribution scores and summary data
structures consumed by the LLM explainer and the UI.

Responsible-AI note
───────────────────
SHAP values quantify each feature's *marginal contribution to the model's
output*, NOT causal influence on the student's real-world situation.
All downstream consumers must frame these as "contributing signals" or
"correlations," never as root causes.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

import config as cfg

logger = logging.getLogger(__name__)

FEATURE_COLS = list(cfg.FEATURE_RANGES.keys())


class SHAPExplainerWrapper:
    """
    Robust wrapper around ``shap.LinearExplainer`` that provides feature
    attribution dictionaries and human-readable signal breakdowns for
    scikit-learn Logistic Regression predictions.
    """

    def __init__(self, base_model, X_background: Optional[pd.DataFrame] = None):
        """
        Parameters
        ----------
        base_model : LogisticRegression
            The base scikit-learn Logistic Regression model.
        X_background : pd.DataFrame or None
            Background dataset used by LinearExplainer to compute expectations.
        """
        self.base_model = base_model
        self.uses_prob = False

        if X_background is not None:
            bg_data = X_background[FEATURE_COLS]
            if len(bg_data) > 100:
                bg_data = bg_data.sample(100, random_state=cfg.RANDOM_SEED)
            self.X_background = bg_data
            try:
                self.explainer = shap.LinearExplainer(
                    base_model,
                    masker=self.X_background,
                )
                logger.info("SHAP LinearExplainer initialized with background masker.")
            except Exception as exc:
                logger.warning("LinearExplainer with masker failed (%s); trying positional init.", exc)
                try:
                    self.explainer = shap.LinearExplainer(base_model, self.X_background)
                    logger.info("SHAP LinearExplainer initialized with positional background data.")
                except Exception as exc2:
                    logger.warning("Positional init also failed (%s); using zero background.", exc2)
                    self.explainer = shap.LinearExplainer(base_model, np.zeros((1, len(FEATURE_COLS))))
        else:
            self.X_background = None
            self.explainer = shap.LinearExplainer(base_model, np.zeros((1, len(FEATURE_COLS))))
            logger.info("SHAP LinearExplainer initialized without background data.")

    def explain_record(
        self,
        record: pd.DataFrame,
    ) -> Dict:
        """
        Compute SHAP values for a single record (1-row DataFrame).

        Returns
        -------
        dict with keys:
            - ``shap_values``         : dict[str, float]
            - ``base_value``          : float
            - ``model_output``        : float
            - ``feature_values``      : dict[str, float]
            - ``relative_impact_pct`` : dict[str, float] (% of total signal)
            - ``impact_summaries``    : dict[str, str] (plain English description)
            - ``top_positive``        : list[tuple] (features elevating support probability)
            - ``top_negative``        : list[tuple] (features reducing support probability)
            - ``uses_prob``           : bool
        """
        if len(record) != 1:
            raise ValueError("explain_record expects exactly 1 row.")

        record = record[FEATURE_COLS]  # enforce column order
        shap_values_obj = self.explainer(record)

        # Explainer may return multi-output arrays; take class-1 slice
        sv = shap_values_obj.values[0]
        if sv.ndim > 1:
            if sv.shape[-1] > 1:
                sv = sv[:, 1]
            else:
                sv = sv.squeeze()

        base_val = shap_values_obj.base_values[0]
        if isinstance(base_val, (np.ndarray, list)):
            if len(base_val) > 1:
                base_val = float(base_val[1])
            else:
                base_val = float(base_val[0])
        else:
            base_val = float(base_val)

        shap_dict: Dict[str, float] = {
            feat: float(sv[i]) for i, feat in enumerate(FEATURE_COLS)
        }
        feature_vals: Dict[str, float] = {
            feat: float(record.iloc[0][feat]) for feat in FEATURE_COLS
        }

        total_abs_shap = sum(abs(v) for v in shap_dict.values())
        relative_impact = {
            feat: round((abs(val) / total_abs_shap * 100), 1) if total_abs_shap > 0 else 0.0
            for feat, val in shap_dict.items()
        }

        # Human-readable impact descriptions
        impact_summaries = {}
        for feat, val in shap_dict.items():
            name = cfg.FEATURE_DISPLAY_NAMES.get(feat, feat)
            if self.uses_prob:
                delta_str = f"{val * 100:+.1f}%"
                if val > 0:
                    impact_summaries[feat] = f"{name}: increases support probability by {delta_str} (acute load factor)"
                else:
                    impact_summaries[feat] = f"{name}: decreases support probability by {delta_str} (protective academic buffer)"
            else:
                if val > 0:
                    impact_summaries[feat] = f"{name}: positive correlational signal (+{val:.3f} logit)"
                else:
                    impact_summaries[feat] = f"{name}: protective correlational buffer ({val:.3f} logit)"

        # Rank features by absolute SHAP magnitude
        sorted_feats = sorted(
            shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True,
        )
        top_pos = [(f, v) for f, v in sorted_feats if v > 0]
        top_neg = [(f, v) for f, v in sorted_feats if v < 0]

        result = {
            "shap_values":          shap_dict,
            "base_value":           base_val,
            "model_output":         base_val + sum(shap_dict.values()),
            "feature_values":       feature_vals,
            "relative_impact_pct":  relative_impact,
            "impact_summaries":     impact_summaries,
            "top_positive":         top_pos,
            "top_negative":         top_neg,
            "uses_prob":            self.uses_prob,
        }
        logger.debug("SHAP explanation: %s", result)
        return result

    def explain_batch(
        self, X: pd.DataFrame,
    ) -> List[Dict]:
        """Return a list of explanation dicts, one per row."""
        return [
            self.explain_record(X.iloc[[i]]) for i in range(len(X))
        ]

    def get_shap_explanation_object(
        self,
        record: pd.DataFrame,
    ) -> shap.Explanation:
        """
        Return the formatted ``shap.Explanation`` object with human-readable
        feature display names for waterfall and bar plots.
        """
        record = record[FEATURE_COLS]
        explanation = self.explainer(record)

        # Handle multi-output: pick class-1
        if explanation.values.ndim == 3:
            explanation.values = explanation.values[:, :, 1]
            if hasattr(explanation.base_values, "ndim") and explanation.base_values.ndim > 1:
                explanation.base_values = explanation.base_values[:, 1]

        # Use beautiful feature names on charts
        explanation.feature_names = [
            cfg.FEATURE_DISPLAY_NAMES.get(f, f) for f in FEATURE_COLS
        ]
        return explanation


# ──────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data_engine import generate_synthetic_data
    from model_pipeline import split_data, train_calibrated_model

    df = generate_synthetic_data()
    X_train, X_test, y_train, y_test = split_data(df)
    _, base_model = train_calibrated_model(X_train, y_train)

    explainer = SHAPExplainerWrapper(base_model)
    sample = X_test.iloc[[0]]
    explanation = explainer.explain_record(sample)

    print("Feature values:", explanation["feature_values"])
    print("SHAP values:   ", explanation["shap_values"])
    print("Base value:    ", explanation["base_value"])
    print("Model output:  ", explanation["model_output"])
    print("Top positive:  ", explanation["top_positive"])
    print("Top negative:  ", explanation["top_negative"])
