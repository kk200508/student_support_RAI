"""
config.py — Centralised configuration for the RAI Student-Support Prioritization Pipeline.

All tuneable constants, feature specifications, ethical-guardrail settings,
and LLM connection details live here so that every downstream module imports
from a single source of truth.

Responsible-AI note
───────────────────
This project uses **synthetic data only** and must NEVER be deployed for
punitive, diagnostic, or ranking decisions.  See MODEL_CARD.md for the full
intended-use boundary.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ──────────────────────────────────────────────────────────────────────
# 1.  SYNTHETIC-DATA GENERATION
# ──────────────────────────────────────────────────────────────────────
NUM_SYNTHETIC_RECORDS: int = 2_000
RANDOM_SEED: int = 42

# Feature specifications:
# 1. semester                   | Integer | 1–8
# 2. attendance_rate            | Float   | 40.0–100.0 (%)
# 3. study_hours_per_week       | Float   | 2.0–40.0 (hrs)
# 4. assignment_completion_rate | Float   | 20.0–100.0 (%)
# 5. midterm_score              | Float   | 20.0–100.0
# 6. lms_interactions_per_week  | Integer | 0–50
# 7. financial_stress_level     | Integer | 1–5
# 8. sleep_hours_per_night      | Float   | 3.0–10.0 (hrs)
# 9. campus_engagement_score    | Integer | 1–10
# 10. first_generation_student  | Integer | 0 or 1

FEATURE_RANGES: Dict[str, Tuple[float, float]] = {
    "semester":                   (1,     8),
    "attendance_rate":            (40.0,  100.0),
    "study_hours_per_week":       (2.0,   40.0),
    "assignment_completion_rate": (20.0,  100.0),
    "midterm_score":              (20.0,  100.0),
    "lms_interactions_per_week":  (0,     50),
    "financial_stress_level":     (1,     5),
    "sleep_hours_per_night":      (3.0,   10.0),
    "campus_engagement_score":    (1,     10),
    "first_generation_student":   (0,     1),
}

# Integer-constrained features
INTEGER_FEATURES: List[str] = [
    "semester",
    "lms_interactions_per_week",
    "financial_stress_level",
    "campus_engagement_score",
    "first_generation_student",
]

# Weights for the sigmoid probability that derives `needs_support`
# Positive weights increase support probability (stress/risk signals)
# Negative weights reduce support probability (protective buffer signals)
SIGMOID_WEIGHTS: Dict[str, float] = {
    "semester":                    0.05,
    "attendance_rate":            -0.035,
    "study_hours_per_week":       -0.040,
    "assignment_completion_rate": -0.030,
    "midterm_score":              -0.035,
    "lms_interactions_per_week":  -0.025,
    "financial_stress_level":      0.45,
    "sleep_hours_per_night":      -0.20,
    "campus_engagement_score":    -0.12,
    "first_generation_student":    0.30,
}
SIGMOID_BIAS: float = 6.2        # calibrated intercept for balanced prior
NOISE_SCALE: float  = 0.15       # std-dev of Gaussian noise added to logit

# ──────────────────────────────────────────────────────────────────────
# 2.  MODEL TRAINING & CALIBRATION (Scikit-Learn Logistic Regression)
# ──────────────────────────────────────────────────────────────────────
TEST_SIZE: float = 0.20
CALIBRATION_METHOD: str = "isotonic"   # "sigmoid" (Platt) or "isotonic"

LOGISTIC_REGRESSION_PARAMS: Dict = {
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": RANDOM_SEED,
}

# ──────────────────────────────────────────────────────────────────────
# 3.  UNCERTAINTY / DEFERRAL ENGINE
# ──────────────────────────────────────────────────────────────────────
UNCERTAINTY_BAND: Tuple[float, float] = (0.45, 0.55)
DEFERRAL_FLAG: str = "⚠️ Requires Human Review"

# ──────────────────────────────────────────────────────────────────────
# 4.  LLM (LOCAL QWEN — Ollama / Local Runner)
# ──────────────────────────────────────────────────────────────────────
LLM_PROVIDER: str    = os.environ.get("LLM_PROVIDER", "ollama")  # "ollama" or "openai_compatible"
LLM_BASE_URL: str    = os.environ.get("LLM_BASE_URL", "http://localhost:11434")
LLM_API_KEY: str     = os.environ.get("LLM_API_KEY", "ollama")
LLM_MODEL_NAME: str  = os.environ.get("LLM_MODEL_NAME", "qwen2.5:3b")
LLM_TEMPERATURE: float = 0.3
LLM_MAX_TOKENS: int    = 350
LLM_TIMEOUT: int       = 90                 # seconds

# ──────────────────────────────────────────────────────────────────────
# 5.  APPROVED RESOURCE CATALOGUE
# ──────────────────────────────────────────────────────────────────────
@dataclass
class SupportResource:
    """A single pre-approved, voluntary support option."""
    name: str
    description: str
    category: str
    voluntary: bool = True          # ALL options must be voluntary

RESOURCE_CATALOGUE: List[SupportResource] = [
    SupportResource(
        name="Emergency Student Aid & Financial Planning Counseling",
        description="Confidential session on grant applications, textbook assistance, and emergency relief funds.",
        category="high_financial_stress",
    ),
    SupportResource(
        name="Peer Tutoring & Academic Concept Review",
        description="Drop-in or scheduled one-on-one peer-tutoring and midterm concept review sessions.",
        category="low_midterm_or_completion",
    ),
    SupportResource(
        name="Campus Sleep & Wellness Coaching Workshop",
        description="Guided 45-min workshop on rest architecture, healthy routine management, and stress reduction.",
        category="low_sleep",
    ),
    SupportResource(
        name="First-Gen Scholars Mentorship & Resource Network",
        description="Community peer-mentoring, faculty check-ins, and institutional resource navigation for first-gen students.",
        category="first_generation",
    ),
    SupportResource(
        name="Study Skills & Digital LMS Engagement Coaching",
        description="Assistance with study scheduling, weekly time-blocking, and navigating course portal resources.",
        category="low_engagement_or_lms",
    ),
    SupportResource(
        name="Attendance Recovery & Academic Advising Consultation",
        description="Constructive, supportive consultation to address attendance barriers and course continuity.",
        category="low_attendance",
    ),
]

# ──────────────────────────────────────────────────────────────────────
# 6.  SAFETY / GROUNDING VALIDATION
# ──────────────────────────────────────────────────────────────────────
STIGMATIZING_TERMS: List[str] = [
    "lazy", "failing", "hopeless", "incompetent", "stupid",
    "worthless", "unmotivated", "careless", "bad student",
    "punish", "penalty", "discipline", "sanction", "expel",
    "diagnose", "disorder", "illness", "mental health diagnosis",
]

# Maximum number of resource links the LLM may reference
MAX_RESOURCE_LINKS: int = 4

# ──────────────────────────────────────────────────────────────────────
# 7.  FEATURE DISPLAY NAMES (for UI / explanations)
# ──────────────────────────────────────────────────────────────────────
FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "semester":                   "Current Semester (1–8)",
    "attendance_rate":            "Attendance Rate (%)",
    "study_hours_per_week":       "Weekly Study Hours (hrs)",
    "assignment_completion_rate": "Assignment Completion (%)",
    "midterm_score":              "Midterm Exam Score",
    "lms_interactions_per_week":  "LMS Interactions / Week",
    "financial_stress_level":     "Financial Stress Level (1–5)",
    "sleep_hours_per_night":      "Sleep Hours / Night (hrs)",
    "campus_engagement_score":    "Campus Engagement Score (1–10)",
    "first_generation_student":   "First-Generation Student (0/1)",
}

# ──────────────────────────────────────────────────────────────────────
# 8.  MYSQL DATABASE CONFIGURATION (Environment Variables)
# ──────────────────────────────────────────────────────────────────────
MYSQL_HOST: str      = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_PORT: int      = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER: str      = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD: str  = os.environ.get("MYSQL_PASSWORD", "admin")
MYSQL_DATABASE: str  = os.environ.get("MYSQL_DATABASE", "rai_student_support")
MYSQL_TABLE: str     = "student_evaluations"
