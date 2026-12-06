"""
resource_lookup.py — Stage 5: Approved Resource Lookup Engine

Maps highlighted positive SHAP signals (features pushing the model toward
``needs_support = 1``) to a fixed, pre-approved catalogue of university
support resources.

Responsible-AI note
───────────────────
Every resource listed here is **voluntary and non-punitive**.  No
resource is ever auto-enrolled; the system merely surfaces options for
human-advisor review.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import config as cfg

logger = logging.getLogger(__name__)

# ── Feature signal → catalogue category mapping ───────────────────────
# feature_name → (condition_description, catalogue_category)
_SIGNAL_TO_CATEGORY: Dict[str, Tuple[str, str]] = {
    "financial_stress_level":     ("High financial stress",                   "high_financial_stress"),
    "assignment_completion_rate": ("Low assignment completion",               "low_midterm_or_completion"),
    "midterm_score":              ("Vulnerable midterm examination score",    "low_midterm_or_completion"),
    "sleep_hours_per_night":      ("Insufficient sleep / rest deficits",      "low_sleep"),
    "attendance_rate":            ("Low attendance rate",                     "low_attendance"),
    "study_hours_per_week":       ("Limited weekly study time",               "low_engagement_or_lms"),
    "lms_interactions_per_week":  ("Low digital LMS portal activity",         "low_engagement_or_lms"),
    "campus_engagement_score":    ("Low campus / peer engagement",            "low_engagement_or_lms"),
    "first_generation_student":   ("First-generation student navigation",     "first_generation"),
    "semester":                   ("Advanced semester curriculum load",       "low_midterm_or_completion"),
}


def lookup_resources(
    shap_explanation: Dict,
    top_n: int = cfg.MAX_RESOURCE_LINKS,
) -> List[Dict[str, str]]:
    """
    Given a SHAP explanation dict, return a list of matched support resources
    for the top contributing pressure signals.
    """
    matches: List[Dict[str, str]] = []
    seen_categories: set = set()

    for feat_name, shap_val in shap_explanation.get("top_positive", []):
        if feat_name not in _SIGNAL_TO_CATEGORY:
            continue
        condition_desc, category = _SIGNAL_TO_CATEGORY[feat_name]

        if category in seen_categories:
            continue
        seen_categories.add(category)

        for resource in cfg.RESOURCE_CATALOGUE:
            if resource.category == category:
                matches.append({
                    "resource_name":  resource.name,
                    "description":    resource.description,
                    "trigger_signal": f"{condition_desc} (SHAP: {shap_val:+.3f})",
                    "voluntary":      "Yes — participation is entirely optional.",
                })

        if len(matches) >= top_n:
            break

    logger.info("Matched %d resource(s) for record.", len(matches))
    return matches


def get_all_resources() -> List[Dict[str, str]]:
    """Return the full approved catalogue as a list of dicts."""
    return [
        {
            "resource_name": r.name,
            "description":   r.description,
            "category":      r.category,
            "voluntary":     "Yes",
        }
        for r in cfg.RESOURCE_CATALOGUE
    ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    fake_explanation = {
        "top_positive": [
            ("financial_stress_level", 0.45),
            ("midterm_score", 0.32),
            ("sleep_hours_per_night", 0.25),
        ],
        "top_negative": [
            ("attendance_rate", -0.30),
        ],
        "feature_values": {
            "semester": 4,
            "attendance_rate": 88.0,
            "study_hours_per_week": 14.0,
            "assignment_completion_rate": 60.0,
            "midterm_score": 52.0,
            "lms_interactions_per_week": 10,
            "financial_stress_level": 4,
            "sleep_hours_per_night": 5.0,
            "campus_engagement_score": 4,
            "first_generation_student": 1,
        },
    }
    for r in lookup_resources(fake_explanation):
        print(r)
