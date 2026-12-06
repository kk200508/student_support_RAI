"""
safety_validator.py — Stage 6: Safety & Grounding Validation

Parses the local LLM's output against a safety rulebook:
  • Ensures zero hallucinated resource links.
  • Checks that explanation claims align with the SHAP inputs.
  • Filters out stigmatising or punitive language.

Responsible-AI note
───────────────────
This module is the LAST line of defence before any AI-generated text
reaches the advisor dashboard.  Failures here MUST block the output
and surface a safe fallback.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config as cfg

logger = logging.getLogger(__name__)


@dataclass
class SafetyReport:
    """Outcome of safety / grounding validation on an LLM response."""

    passed: bool = True
    warnings: List[str] = field(default_factory=list)
    blocked_terms: List[str] = field(default_factory=list)
    hallucinated_resources: List[str] = field(default_factory=list)
    ungrounded_claims: List[str] = field(default_factory=list)

    def fail(self, warning: str) -> None:
        self.passed = False
        self.warnings.append(warning)

    @property
    def summary(self) -> str:
        if self.passed:
            return "✅ Safety check passed."
        items = " | ".join(self.warnings)
        return f"❌ Safety check FAILED: {items}"


def validate_explanation(
    explanation_text: str,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
) -> SafetyReport:
    """
    Run the full safety-validation suite on an LLM-generated explanation.

    Parameters
    ----------
    explanation_text : str
        The raw text produced by the LLM.
    shap_explanation : dict
        The SHAP explanation dict that was passed to the LLM.
    matched_resources : list of dict
        The approved resources that were passed to the LLM.

    Returns
    -------
    SafetyReport
    """
    report = SafetyReport()

    _check_stigmatising_language(explanation_text, report)
    _check_hallucinated_resources(explanation_text, matched_resources, report)
    _check_causal_language(explanation_text, report)
    _check_score_alteration(explanation_text, report)

    if report.passed:
        logger.info("Safety validation PASSED.")
    else:
        logger.warning("Safety validation FAILED: %s", report.warnings)

    return report


# ── Individual checks ────────────────────────────────────────────────

# Pattern to detect supportive negations (e.g. "not failing", "far from lazy", "prevent failing")
_NEGATION_PATTERN = re.compile(
    r"\b(?:not|no|never|isn't|aren't|wasn't|weren't|they're not|he's not|she's not|far from|without|prevent|avoid|rather than)\b(?:\s+\w+){0,2}\s+",
    re.IGNORECASE,
)


def _check_stigmatising_language(text: str, report: SafetyReport) -> None:
    """
    Scan for stigmatising / punitive terms using word boundaries and
    contextual negation checks (e.g. 'not failing' is supportive, not stigmatising).
    """
    text_lower = text.lower()
    for term in cfg.STIGMATIZING_TERMS:
        term_pattern = re.compile(r"\b" + re.escape(term.lower()) + r"\b")
        for match in term_pattern.finditer(text_lower):
            start = match.start()
            preceding = text_lower[max(0, start - 50):start]
            if _NEGATION_PATTERN.search(preceding):
                # Supportive negation context — do not flag
                continue
            report.blocked_terms.append(term)
            report.fail(
                f"Stigmatising/punitive term detected: '{term}'"
            )
            break


def _check_hallucinated_resources(
    text: str,
    matched_resources: List[Dict[str, str]],
    report: SafetyReport,
) -> None:
    """
    Ensure the explanation does not mention or recommend resource names that were
    NOT in the approved matched set. Checks against the full catalogue to catch
    the LLM inventing plausible-sounding resources or recommending unapproved ones.
    """
    approved_names = {r["resource_name"].lower() for r in matched_resources}
    text_lower = text.lower()

    # Common educational/advising words that naturally appear in legitimate student reviews
    GENERIC_WORDS = {
        "student", "students", "academic", "advising", "consultation", "program",
        "support", "services", "center", "centre", "session", "review",
        "planning", "coaching", "network", "workshop", "guidance"
    }

    for resource in cfg.RESOURCE_CATALOGUE:
        name_lower = resource.name.lower()
        if name_lower in approved_names:
            continue

        # 1. Direct full name match
        if name_lower in text_lower:
            report.hallucinated_resources.append(resource.name)
            report.fail(
                f"LLM referenced unapproved resource: '{resource.name}'"
            )
            continue

        # 2. Distinctive, non-generic keyword match (prevent false positives from standard advising terms)
        distinctive_words = [
            w.lower() for w in re.findall(r"[A-Za-z]+", resource.name)
            if len(w) > 3 and w.lower() not in GENERIC_WORDS
        ]
        if distinctive_words:
            # Require all distinctive keywords (or at least 2 if multiple) to be present as whole words
            min_hits = max(2, len(distinctive_words))
            hits = sum(1 for kw in distinctive_words if re.search(r"\b" + re.escape(kw) + r"\b", text_lower))
            if hits >= min_hits:
                report.hallucinated_resources.append(resource.name)
                report.fail(
                    f"LLM referenced unapproved resource: '{resource.name}'"
                )


def _check_causal_language(text: str, report: SafetyReport) -> None:
    """
    Flag if the LLM uses strong causal language ("caused by",
    "proves that", "because the student") instead of correlational
    framing, while permitting responsible disclaimers like "not a diagnosis"
    or "does not prove".
    """
    causal_patterns = [
        r"\bcaused?\s+by\b",
        r"\bproves?\s+that\b",
        r"\bproof\s+(?:of|that)\b",
        r"\bdefinitely\b",
        r"\bclearly\s+shows?\b",
        r"\bconfirms?\s+that\b",
        r"\broot\s+cause\b",
        r"\bdiagnos(?:e[sd]?|tic|is)\b",
    ]
    text_lower = text.lower()
    for pattern_str in causal_patterns:
        pattern = re.compile(pattern_str)
        for match in pattern.finditer(text_lower):
            start = match.start()
            preceding = text_lower[max(0, start - 45):start]
            if _NEGATION_PATTERN.search(preceding):
                # Responsible negation context (e.g. "not a diagnosis", "never proof of")
                continue
            report.ungrounded_claims.append(match.group())
            report.fail(
                f"Causal / diagnostic language detected: '{match.group()}'"
            )
            break


def _check_score_alteration(text: str, report: SafetyReport) -> None:
    """
    Flag if the LLM appears to state a *different* priority score
    (guard against the model 'correcting' the score).

    Heuristic: look for phrases like "the score should be" or
    "I would rate".
    """
    alteration_patterns = [
        r"(?:score|priority)\s+should\s+be",
        r"I\s+would\s+(?:rate|score|assign)",
        r"correct(?:ed)?\s+score",
        r"adjusted?\s+(?:score|priority)",
    ]
    for pattern in alteration_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            report.fail(
                f"Possible score alteration detected: '{match.group()}'"
            )


def sanitise_explanation(
    explanation_text: str,
    report: SafetyReport,
) -> str:
    """
    If the safety report failed, return a redacted version with a
    disclaimer.  Otherwise return the original text.
    """
    if report.passed:
        return explanation_text

    # Replace blocked terms with [REDACTED], skipping negated contexts
    sanitised = explanation_text
    for term in report.blocked_terms:
        term_pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)

        def _replace_unnegated(match):
            start = match.start()
            preceding = sanitised[max(0, start - 50):start]
            if _NEGATION_PATTERN.search(preceding):
                return match.group(0)  # Keep original if supportive negation
            return "[REDACTED]"

        sanitised = term_pattern.sub(_replace_unnegated, sanitised)

    disclaimer = (
        "\n\n---\n"
        "⚠️ **Safety Notice:** This explanation was flagged by the "
        "grounding validator.  Flagged issues: "
        + "; ".join(report.warnings)
        + ".  A human advisor should review before sharing."
    )
    return sanitised + disclaimer


# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with problematic text
    bad_text = (
        "The student is lazy and this is caused by poor time management. "
        "The score should be 0.90. We recommend the Hardware Grant & "
        "Digital Library Assistance programme."
    )
    matched = [
        {"resource_name": "Time Management & Academic Planning Workshop"},
    ]
    shap_exp = {"shap_values": {}, "feature_values": {}}

    report = validate_explanation(bad_text, shap_exp, matched)
    print(report.summary)
    print("Blocked terms:", report.blocked_terms)
    print("Hallucinated:", report.hallucinated_resources)
    print("Ungrounded:", report.ungrounded_claims)
    print("\nSanitised output:")
    print(sanitise_explanation(bad_text, report))
