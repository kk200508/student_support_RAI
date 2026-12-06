"""
data_engine.py — Stage 1: Synthetic Data Engine

Generates tabbed survey records containing 10 academic and student-life
stress indicators plus a binary `needs_support` target derived via a weighted
sigmoid probability with added Gaussian noise.

Responsible-AI note
───────────────────
ALL data produced by this module is **fully synthetic / artificial**.  It
must NOT be confused with real student records.  The sigmoid weights are
hand-tuned to produce a plausible class balance — they carry no empirical
or causal meaning.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically-stable sigmoid."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )


def generate_synthetic_data(
    n: int = cfg.NUM_SYNTHETIC_RECORDS,
    seed: int = cfg.RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate *n* synthetic student-survey records using 10 features:
      1. semester (1-8)
      2. attendance_rate (40-100)
      3. study_hours_per_week (2-40)
      4. assignment_completion_rate (20-100)
      5. midterm_score (20-100)
      6. lms_interactions_per_week (0-50)
      7. financial_stress_level (1-5)
      8. sleep_hours_per_night (3-10)
      9. campus_engagement_score (1-10)
      10. first_generation_student (0/1)
    """
    rng = np.random.default_rng(seed)

    data = {
        "semester": rng.integers(
            int(cfg.FEATURE_RANGES["semester"][0]),
            int(cfg.FEATURE_RANGES["semester"][1]) + 1,
            size=n,
        ),
        "attendance_rate": rng.uniform(
            *cfg.FEATURE_RANGES["attendance_rate"], size=n
        ).round(1),
        "study_hours_per_week": rng.uniform(
            *cfg.FEATURE_RANGES["study_hours_per_week"], size=n
        ).round(1),
        "assignment_completion_rate": rng.uniform(
            *cfg.FEATURE_RANGES["assignment_completion_rate"], size=n
        ).round(1),
        "midterm_score": rng.uniform(
            *cfg.FEATURE_RANGES["midterm_score"], size=n
        ).round(1),
        "lms_interactions_per_week": rng.integers(
            int(cfg.FEATURE_RANGES["lms_interactions_per_week"][0]),
            int(cfg.FEATURE_RANGES["lms_interactions_per_week"][1]) + 1,
            size=n,
        ),
        "financial_stress_level": rng.integers(
            int(cfg.FEATURE_RANGES["financial_stress_level"][0]),
            int(cfg.FEATURE_RANGES["financial_stress_level"][1]) + 1,
            size=n,
        ),
        "sleep_hours_per_night": rng.uniform(
            *cfg.FEATURE_RANGES["sleep_hours_per_night"], size=n
        ).round(1),
        "campus_engagement_score": rng.integers(
            int(cfg.FEATURE_RANGES["campus_engagement_score"][0]),
            int(cfg.FEATURE_RANGES["campus_engagement_score"][1]) + 1,
            size=n,
        ),
        "first_generation_student": rng.integers(0, 2, size=n),
    }

    df = pd.DataFrame(data)

    # --- Derive target via weighted sigmoid + noise ----------------------
    logit = cfg.SIGMOID_BIAS
    for feat, weight in cfg.SIGMOID_WEIGHTS.items():
        logit = logit + weight * df[feat].values

    noise = rng.normal(loc=0.0, scale=cfg.NOISE_SCALE, size=n)
    prob = _sigmoid(logit + noise)
    df["needs_support"] = (rng.random(n) < prob).astype(int)

    logger.info(
        "Generated %d synthetic records  |  support=1 rate: %.1f%%",
        len(df),
        df["needs_support"].mean() * 100,
    )
    return df


def export_to_excel(
    df: pd.DataFrame,
    path: str = "synthetic_student_data.xlsx",
) -> str:
    """Export the DataFrame to an Excel workbook and return the file path."""
    df.to_excel(path, index=False, engine="openpyxl")
    logger.info("Exported synthetic data → %s", path)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = generate_synthetic_data()
    print(df.head(10))
    print(f"\nClass balance:\n{df['needs_support'].value_counts(normalize=True)}")
    export_to_excel(df)
