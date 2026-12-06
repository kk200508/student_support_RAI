"""
uncertainty_engine.py — Stage 3: Uncertainty & Deferral Engine

Inspects incoming survey records for:
  • Missing or invalid entries.
  • Out-of-bounds inputs.
  • Integer constraints on discrete fields.
  • High-uncertainty / low-confidence predictions (probabilities near 0.50).

When any check triggers, the record is flagged for human review and the
pipeline withholds automated categorisation.

Responsible-AI note
───────────────────
Deferring uncertain cases to a human advisor is a core safety mechanism.
Automated scores must NEVER override a qualified advisor's judgment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)

FEATURE_COLS = list(cfg.FEATURE_RANGES.keys())


@dataclass
class ValidationResult:
    """Outcome of validating a single student record."""

    is_valid: bool = True
    issues: List[str] = field(default_factory=list)
    deferred: bool = False
    deferral_reason: Optional[str] = None

    def flag_issue(self, message: str) -> None:
        self.issues.append(message)
        self.is_valid = False

    def flag_deferral(self, reason: str) -> None:
        self.deferred = True
        self.deferral_reason = reason

    @property
    def status_label(self) -> str:
        if self.deferred:
            return cfg.DEFERRAL_FLAG
        if not self.is_valid:
            return "❌ Invalid Input"
        return "✅ Valid"


def validate_record(record: Dict[str, object]) -> ValidationResult:
    """
    Validate a single survey record against the schema in ``config``.

    Parameters
    ----------
    record : dict
        Feature-name → value mapping.

    Returns
    -------
    ValidationResult
        Contains validity flag, list of issues, and deferral status.
    """
    result = ValidationResult()

    # ── 1. Missing fields ────────────────────────────────────────────
    for feat in FEATURE_COLS:
        val = record.get(feat)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            result.flag_issue(f"Missing value for '{feat}'.")
            result.flag_deferral("Missing data detected — routing to human review.")

    if result.deferred:
        return result          # no point in range-checking missing values

    # ── 2. Type coercion & range checks ──────────────────────────────
    for feat, (lo, hi) in cfg.FEATURE_RANGES.items():
        val = record.get(feat)
        try:
            val = float(val)
        except (TypeError, ValueError):
            result.flag_issue(
                f"Non-numeric value for '{feat}': {val!r}."
            )
            result.flag_deferral("Non-numeric input detected — routing to human review.")
            continue

        if val < lo or val > hi:
            result.flag_issue(
                f"Out-of-bounds '{feat}' = {val} (expected {lo}–{hi})."
            )
            result.flag_deferral(
                f"Out-of-bounds value for '{feat}' — routing to human review."
            )

    # ── 3. Integer constraint on discrete features ────────────────────
    for int_feat in cfg.INTEGER_FEATURES:
        val = record.get(int_feat)
        if val is not None:
            try:
                if float(val) != int(float(val)):
                    result.flag_issue(
                        f"'{int_feat}' must be an integer, got {val}."
                    )
                    result.flag_deferral(
                        f"Non-integer value for '{int_feat}' — routing to human review."
                    )
            except (TypeError, ValueError):
                pass  # already caught above

    return result


def check_prediction_uncertainty(
    probability: float,
    band: Tuple[float, float] = cfg.UNCERTAINTY_BAND,
) -> ValidationResult:
    """
    Flag a prediction whose calibrated probability falls inside the
    uncertainty band (default 0.45–0.55).
    """
    result = ValidationResult()
    if band[0] <= probability <= band[1]:
        result.flag_deferral(
            f"Prediction probability {probability:.2f} is within the "
            f"uncertainty band ({band[0]:.2f}–{band[1]:.2f}).  "
            f"Automated categorisation withheld — routing to human review."
        )
    return result


def validate_and_screen(
    record: Dict[str, object],
    probability: Optional[float] = None,
) -> ValidationResult:
    """
    Run full validation: input checks + (optionally) uncertainty screening.
    """
    result = validate_record(record)

    if probability is not None and result.is_valid:
        unc = check_prediction_uncertainty(probability)
        if unc.deferred:
            result.flag_deferral(unc.deferral_reason)

    if result.deferred:
        logger.warning(
            "Record deferred → %s  |  Issues: %s",
            result.deferral_reason,
            result.issues or "none",
        )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    good = {
        "semester": 4,
        "attendance_rate": 82.5,
        "study_hours_per_week": 18.0,
        "assignment_completion_rate": 85.0,
        "midterm_score": 74.0,
        "lms_interactions_per_week": 22,
        "financial_stress_level": 2,
        "sleep_hours_per_night": 7.0,
        "campus_engagement_score": 6,
        "first_generation_student": 0,
    }
    print("Good record:", validate_and_screen(good, probability=0.72))
    bad1 = {**good, "midterm_score": None}
    print("Missing midterm:", validate_and_screen(bad1))
    bad2 = {**good, "attendance_rate": 150.0}
    print("Out-of-bounds:", validate_and_screen(bad2))
    print("Uncertain:", validate_and_screen(good, probability=0.50))
