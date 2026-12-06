"""
llm_explainer.py — Stage 4b: Local LLM Explanation via Local Qwen (Ollama)

Constructs a structured prompt containing ONLY validated numerical scores
and SHAP feature attributions, sends it to the local Qwen model running
via Ollama (http://localhost:11434), and returns the grounded, supportive
explanation.

Responsible-AI note
───────────────────
The LLM is instructed to:
  • Explain ONLY the provided numerical factors and score.
  • NOT invent unstated causes, real-world assumptions, or unverified links.
  • Maintain a supportive, non-judgmental tone.
  • Never change the numerical priority score or render disciplinary judgments.

All outputs are post-validated by ``safety_validator.py``.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

import requests

try:
    from openai import OpenAI, APIConnectionError, APITimeoutError
    _OPENAI_AVAILABLE = True
except (ImportError, Exception):
    _OPENAI_AVAILABLE = False
    OpenAI = None
    APIConnectionError = Exception
    APITimeoutError = Exception

try:
    import ollama as ollama_lib
    _OLLAMA_LIB_AVAILABLE = True
except (ImportError, Exception):
    _OLLAMA_LIB_AVAILABLE = False

import config as cfg
from safety_validator import validate_explanation, sanitise_explanation

logger = logging.getLogger(__name__)

# ── System prompt (safety-bounded) ───────────────────────────────────
SYSTEM_PROMPT = """\
You are an expert Responsible-AI Academic Mentor and Student Success Specialist
embedded in an educational decision-support system for university students.
Your evaluation is grounded in objective academic, wellness, and engagement indicators
(attendance rate, weekly study hours, assignment completion, midterm score, digital LMS activity,
financial stress level, nightly sleep, campus engagement score, and first-generation status).

STRICT RULES — you MUST follow every one:
1. Explain ONLY the numerical factors and score given to you. Do NOT
   invent causes, backstories, diagnoses, or assumptions about the
   student's personal life.
2. Frame every SHAP contribution as an "observed correlational signal" or
   "model attribution." NEVER call it a cause, proof, or diagnosis.
3. Maintain an empathetic, strengths-oriented tone. NEVER use punitive or
   stigmatising words such as "failing", "lazy", "hopeless", or "incompetent" —
   focus on strengths, growth, balance, and positive support opportunities.
4. Do NOT alter, override, or recompute the priority score.
5. Do NOT recommend any resource not explicitly listed in the approved
   resources section. If no resources are listed, say "No matched
   resources at this time."
6. Provide a rich, structured advisory brief:
   - Priority Summary & Advisor Posture
   - Contributing Signals & Buffers (explaining what SHAP means in plain terms)
   - Approved Voluntary Roadmap
"""


def _build_user_prompt(
    priority_score: float,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
) -> str:
    """
    Assemble the structured user prompt from validated data.
    """
    feat_lines = "\n".join(
        f"  • {cfg.FEATURE_DISPLAY_NAMES.get(f, f)}: "
        f"{shap_explanation['feature_values'].get(f, 'N/A')}"
        for f in shap_explanation.get("feature_values", {})
    )

    if "impact_summaries" in shap_explanation and shap_explanation["impact_summaries"]:
        shap_lines = "\n".join(
            f"  • {desc}" for desc in shap_explanation["impact_summaries"].values()
        )
    else:
        shap_lines = "\n".join(
            f"  • {cfg.FEATURE_DISPLAY_NAMES.get(f, f)}: SHAP = {v:+.4f}"
            for f, v in sorted(
                shap_explanation.get("shap_values", {}).items(),
                key=lambda kv: abs(kv[1]),
                reverse=True,
            )
        )

    if matched_resources:
        res_lines = "\n".join(
            f"  • {r['resource_name']}: {r['description']} "
            f"(Trigger: {r['trigger_signal']})"
            for r in matched_resources
        )
    else:
        res_lines = "  (none matched)"

    return (
        f"PRIORITY SCORE (calibrated probability): {priority_score:.3f}\n\n"
        f"VERIFIED FEATURE VALUES (Academic, Wellness & Engagement Profile):\n{feat_lines}\n\n"
        f"SHAP ATTRIBUTIONS (model correlation signals):\n{shap_lines}\n\n"
        f"APPROVED RESOURCES MATCHED:\n{res_lines}\n\n"
        f"Please provide an insightful, structured, supportive explanation for an academic advisor."
    )


def _query_local_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    base_url: str = cfg.LLM_BASE_URL,
    model: str = cfg.LLM_MODEL_NAME,
    temperature: float = cfg.LLM_TEMPERATURE,
    max_tokens: int = cfg.LLM_MAX_TOKENS,
    timeout: int = cfg.LLM_TIMEOUT,
    api_key: str = cfg.LLM_API_KEY,
) -> str:
    """
    Query local Qwen via Ollama (http://localhost:11434).
    Uses the Ollama /api/chat endpoint directly — no LM Studio required.
    Falls back to any OpenAI-compatible local endpoint if configured.
    """
    # 1. Try Ollama native API (primary — local Qwen on laptop)
    ollama_url = f"{base_url.rstrip('/')}/api/chat"
    try:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        resp = requests.post(ollama_url, json=payload, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            content = data.get("message", {}).get("content", "").strip()
            if content:
                return content
        raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")
    except requests.exceptions.ConnectionError:
        pass  # Ollama not running — try OpenAI-compatible fallback

    # 2. OpenAI-compatible local endpoint (secondary fallback if explicitly configured)
    if _OPENAI_AVAILABLE and cfg.LLM_PROVIDER == "openai_compatible":
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()

    raise RuntimeError(
        f"Cannot reach local Qwen at {base_url}. "
        "Ensure Ollama is running: 'ollama serve' and model is pulled: 'ollama pull qwen2.5'"
    )


def check_llm_status(
    base_url: str = cfg.LLM_BASE_URL,
    api_key: str = cfg.LLM_API_KEY,
    timeout: float = 2.5,
) -> Dict[str, object]:
    """
    Check if the local Qwen model (via Ollama) is reachable and list loaded models.

    Returns
    -------
    dict with keys:
        - ``online``: bool
        - ``models``: list of str
        - ``configured_model``: str
        - ``provider``: str
        - ``error``: str | None
    """
    # Check Ollama /api/tags endpoint
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            models_data = resp.json().get("models", [])
            models = [m.get("name") for m in models_data if "name" in m]
            return {
                "online": True,
                "models": models,
                "configured_model": cfg.LLM_MODEL_NAME,
                "provider": "Local Qwen (Ollama)",
                "error": None,
            }
    except Exception as exc:
        ollama_err = str(exc)

    # OpenAI-compatible secondary check if explicitly configured
    if _OPENAI_AVAILABLE and cfg.LLM_PROVIDER == "openai_compatible":
        try:
            client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
            )
            model_list = client.models.list()
            loaded = [m.id for m in model_list.data]
            return {
                "online": True,
                "models": loaded,
                "configured_model": cfg.LLM_MODEL_NAME,
                "provider": "Local OpenAI-Compatible Server",
                "error": None,
            }
        except Exception:
            pass

    return {
        "online": False,
        "models": [],
        "configured_model": cfg.LLM_MODEL_NAME,
        "provider": "Local Qwen (Ollama)",
        "error": (
            f"Cannot connect to Ollama at {base_url}. "
            "Run 'ollama serve' in a terminal, then 'ollama pull qwen2.5'."
        ),
    }


def generate_explanation(
    priority_score: float,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
    *,
    base_url: str = cfg.LLM_BASE_URL,
    api_key: str = cfg.LLM_API_KEY,
    model: str = cfg.LLM_MODEL_NAME,
    temperature: float = cfg.LLM_TEMPERATURE,
    max_tokens: int = cfg.LLM_MAX_TOKENS,
    timeout: int = cfg.LLM_TIMEOUT,
) -> Dict[str, object]:
    """
    Send the structured prompt to the local LLM and return the response.

    Returns
    -------
    dict with keys:
        - ``explanation`` : str   — the LLM-generated narrative
        - ``prompt``      : str   — the full user prompt (for audit)
        - ``success``     : bool  — whether the call succeeded
        - ``error``       : str | None
    """
    user_prompt = _build_user_prompt(
        priority_score, shap_explanation, matched_resources,
    )

    try:
        raw_explanation = _query_local_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            api_key=api_key,
        )
        report = validate_explanation(raw_explanation, shap_explanation, matched_resources)
        safe_explanation = sanitise_explanation(raw_explanation, report)
        logger.info("Local Qwen explanation received (%d chars).", len(safe_explanation))

        return {
            "explanation": safe_explanation,
            "prompt":      user_prompt,
            "success":     True,
            "error":       None,
        }

    except Exception as exc:
        msg = f"Local Qwen call failed at {base_url}: {exc}. Using deterministic fallback."
        logger.warning(msg)
        return _fallback_explanation(priority_score, shap_explanation, matched_resources, msg)


def _fallback_explanation(
    priority_score: float,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
    error_msg: str,
) -> Dict[str, object]:
    """
    Generate a deterministic, template-based explanation when the LLM
    is unavailable — ensuring the pipeline never silently fails.
    """
    top_factors = sorted(
        shap_explanation["shap_values"].items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:3]

    factor_lines = ", ".join(
        f"{cfg.FEATURE_DISPLAY_NAMES.get(f, f)} (SHAP {v:+.3f})"
        for f, v in top_factors
    )

    resource_names = ", ".join(r["resource_name"] for r in matched_resources)

    explanation = (
        f"[Fallback — LLM unavailable]\n\n"
        f"The model assigned a calibrated priority score of {priority_score:.2f}.  "
        f"The top contributing signals were: {factor_lines}.  "
        f"These are correlations observed by the model, not confirmed causes.\n\n"
    )
    if resource_names:
        explanation += (
            f"Based on these signals, the following voluntary resources may be "
            f"helpful: {resource_names}.  "
            f"Participation is entirely optional and subject to advisor approval."
        )
    else:
        explanation += "No specific resources were matched at this time."

    return {
        "explanation": explanation,
        "prompt":      "(fallback — no prompt sent)",
        "success":     False,
        "error":       error_msg,
    }


# ── Prioritization System Prompt ─────────────────────────────────────
PRIORITIZATION_SYSTEM_PROMPT = """\
You are an expert Responsible-AI Academic Mentor and Student Success Specialist
embedded in an educational decision-support system for university students.
Your evaluation is based on 10 holistic student signals covering academic performance,
wellness, engagement, and socio-economic context:
  • Semester (1–8): Higher semesters face more complex coursework.
  • Attendance Rate (%): <75% attendance is an early dropout risk signal.
  • Study Hours per Week: Very low (<8 hrs) or very high (>35 hrs) may both indicate strain.
  • Assignment Completion Rate (%): <60% is a critical academic warning signal.
  • Midterm Score: <50 indicates significant academic difficulty.
  • LMS Interactions per Week: Very low LMS usage (<5) may reflect disengagement.
  • Financial Stress Level (1–5): Score ≥4 is a high-priority socioeconomic signal.
  • Sleep Hours per Night: <5 hrs or >9 hrs may reflect wellness concerns.
  • Campus Engagement Score (1–10): Low engagement may indicate isolation risk.
  • First Generation Student (0/1): First-gen students may face additional transition challenges.

STRICT RESPONSIBLE-AI GUIDELINES:
1. Base your evaluation EXCLUSIVELY on the provided numerical factors and signals.
   Do NOT invent backstories, diagnoses, assumptions, or personal judgments.
2. Frame all SHAP factors as "observed correlational signals" or "model attributions",
   NEVER as confirmed causes, faults, or personal deficiencies.
3. If the score is within the model uncertainty band (0.45 - 0.55) or flagged for deferral,
   designate the status as "⚠️ Deferral for Human Review" and withhold automated triage.
4. Adhere strictly to the priority score thresholds:
   • Calibrated Score >= 0.70: "🔴 High Priority" (Proactive immediate advisor outreach)
   • Calibrated Score 0.55 - 0.69: "🟡 Moderate Priority" (Progress check-in and monitoring)
   • Calibrated Score < 0.45: "🟢 Low Priority" (Standard academic check-in)
   • In uncertainty band (0.45 - 0.55): "⚠️ Deferral for Human Review"
5. Recommend ONLY from the approved voluntary resources matched to this student.
   All interventions are strictly voluntary and require student and advisor consent.
6. Maintain an empathetic, strengths-oriented, non-stigmatising tone. Avoid deficit
   labels like "failing" or "lazy".
7. Structure your response clearly with sections:
   - 🎯 ACADEMIC ADVISOR VERDICT: Priority tier & immediate advising posture.
   - 📊 SIGNAL & FACTOR BREAKDOWN: Plain-English explanation of SHAP impact (probability shift).
   - 🌟 STRENGTHS & BUFFER INDICATORS: Protective factors acknowledged.
   - 🤝 ACTIONABLE ROADMAP: Matching approved voluntary resources.
   - 💬 CONVERSATION STARTERS: 2 empathetic dialogue starters for the mentor.
"""


def _build_prioritization_prompt(
    student_id: str,
    priority_score: float,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
    is_deferred: bool = False,
    deferral_reason: Optional[str] = None,
    raw_features: Optional[Dict[str, object]] = None,
) -> str:
    """
    Construct the individual student evaluation prompt for the local LLM.
    """
    feat_lines = "\n".join(
        f"  • {cfg.FEATURE_DISPLAY_NAMES.get(f, f)}: "
        f"{shap_explanation['feature_values'].get(f, raw_features.get(f, 'N/A') if raw_features else 'N/A')}"
        for f in (shap_explanation.get("feature_values") or (raw_features or {}))
    )

    if "impact_summaries" in shap_explanation and shap_explanation["impact_summaries"]:
        shap_lines = "\n".join(
            f"  • {desc}" for desc in shap_explanation["impact_summaries"].values()
        )
    else:
        shap_lines = "\n".join(
            f"  • {cfg.FEATURE_DISPLAY_NAMES.get(f, f)}: "
            f"SHAP = {v:+.4f}"
            for f, v in sorted(
                shap_explanation.get("shap_values", {}).items(),
                key=lambda kv: abs(kv[1]),
                reverse=True,
            )
        ) if shap_explanation.get("shap_values") else "  (SHAP values pending calculation)"

    if matched_resources:
        res_lines = "\n".join(
            f"  • {r['resource_name']}: {r['description']} (Trigger: {r['trigger_signal']})"
            for r in matched_resources
        )
    else:
        res_lines = "  (No specific resources triggered)"

    status_note = ""
    if is_deferred:
        status_note = f"\nMODEL DEFERRAL ALERT: This record is flagged for human review: {deferral_reason or 'ambiguous prediction or boundary condition'}.\n"
    elif 0.45 <= priority_score <= 0.55:
        status_note = "\nMODEL DEFERRAL ALERT: Calibrated probability lies within the uncertainty zone (0.45 - 0.55). Automated prioritization must be deferred to advisor judgment.\n"

    return (
        f"STUDENT EVALUATION DOSSIER: {student_id}\n"
        f"CALIBRATED PRIORITY SCORE: {priority_score:.3f}\n"
        f"{status_note}\n"
        f"VERIFIED FEATURE VALUES (10-Point Indian CGPA Scale):\n{feat_lines}\n\n"
        f"SHAP ATTRIBUTIONS (model correlation signals):\n{shap_lines}\n\n"
        f"APPROVED VOLUNTARY SUPPORT RESOURCES:\n{res_lines}\n\n"
        f"Please provide your structured, grounded prioritization narrative and recommended advising action for {student_id}."
    )


def prioritize_student_with_llm(
    student_id: str,
    priority_score: float,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
    *,
    is_deferred: bool = False,
    deferral_reason: Optional[str] = None,
    raw_features: Optional[Dict[str, object]] = None,
    base_url: str = cfg.LLM_BASE_URL,
    api_key: str = cfg.LLM_API_KEY,
    model: str = cfg.LLM_MODEL_NAME,
    temperature: float = cfg.LLM_TEMPERATURE,
    max_tokens: int = cfg.LLM_MAX_TOKENS,
    timeout: int = cfg.LLM_TIMEOUT,
) -> Dict[str, object]:
    """
    Evaluate and prioritize a single student using the local LLM.
    Returns structured priority tier, action recommendation, grounded narrative,
    and safety verification report.
    """
    # Determine the strict Responsible-AI tier
    in_uncertainty = (0.45 <= priority_score <= 0.55)
    if is_deferred or in_uncertainty:
        priority_tier = cfg.DEFERRAL_FLAG
        action_rec = "Human Advisor In-Depth Review"
    elif priority_score >= 0.70:
        priority_tier = "🔴 High Priority"
        action_rec = "Proactive Advisor Outreach"
    elif priority_score >= 0.55:
        priority_tier = "🟡 Moderate Priority"
        action_rec = "Progress Monitoring & Check-in"
    else:
        priority_tier = "🟢 Low Priority"
        action_rec = "Standard Academic Advising"

    prompt = _build_prioritization_prompt(
        student_id,
        priority_score,
        shap_explanation,
        matched_resources,
        is_deferred=is_deferred or in_uncertainty,
        deferral_reason=deferral_reason,
        raw_features=raw_features,
    )

    try:
        raw_text = _query_local_llm(
            system_prompt=PRIORITIZATION_SYSTEM_PROMPT,
            user_prompt=prompt,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            api_key=api_key,
        )
        report = validate_explanation(raw_text, shap_explanation, matched_resources)
        safe_text = sanitise_explanation(raw_text, report)

        return {
            "student_id": student_id,
            "priority_score": round(priority_score, 3),
            "priority_tier": priority_tier,
            "action_recommendation": action_rec,
            "explanation": safe_text,
            "raw_explanation": raw_text,
            "prompt": prompt,
            "is_deferred": is_deferred or in_uncertainty,
            "deferral_reason": deferral_reason,
            "matched_resources": matched_resources,
            "safety_report": report,
            "success": True,
            "error": None,
        }

    except Exception as exc:
        msg = f"Local Qwen call failed for {student_id}: {exc}"
        logger.warning("Local Qwen unavailable for %s (%s). Using fallback.", student_id, exc)
        return _fallback_student_prioritization(
            student_id, priority_score, priority_tier, action_rec,
            shap_explanation, matched_resources, is_deferred or in_uncertainty, deferral_reason, msg,
        )


def _fallback_student_prioritization(
    student_id: str,
    priority_score: float,
    priority_tier: str,
    action_rec: str,
    shap_explanation: Dict,
    matched_resources: List[Dict[str, str]],
    is_deferred: bool,
    deferral_reason: Optional[str],
    error_msg: str,
) -> Dict[str, object]:
    """
    Generate a comprehensive, grounded prioritization dossier adhering strictly
    to Responsible AI constraints and Indian university academic standards.
    """
    feat_vals = shap_explanation.get("feature_values", {})
    financial_stress = feat_vals.get("financial_stress_level", 1)
    midterm_val = feat_vals.get("midterm_score", 0.0)
    attendance_val = feat_vals.get("attendance_rate", 0.0)
    sleep_val = feat_vals.get("sleep_hours_per_night", 0.0)
    firstgen = feat_vals.get("first_generation_student", 0)

    top_pos = shap_explanation.get("top_positive", [])
    top_neg = shap_explanation.get("top_negative", [])

    pos_signals = [
        f"**{cfg.FEATURE_DISPLAY_NAMES.get(f, f)}** ({v * 100:+.1f}% probability shift)"
        if shap_explanation.get("uses_prob") else f"**{cfg.FEATURE_DISPLAY_NAMES.get(f, f)}** (SHAP {v:+.3f})"
        for f, v in top_pos[:2]
    ]
    neg_signals = [
        f"**{cfg.FEATURE_DISPLAY_NAMES.get(f, f)}** ({v * 100:+.1f}% probability shift)"
        if shap_explanation.get("uses_prob") else f"**{cfg.FEATURE_DISPLAY_NAMES.get(f, f)}** (SHAP {v:+.3f})"
        for f, v in top_neg[:2]
    ]

    res_names = [f"• **{r['resource_name']}**: {r['description']} (Trigger: {r['trigger_signal']})" for r in matched_resources]

    # Academic profile context based on new features
    if financial_stress >= 4:
        profile_context = f"The student reports a financial stress level of {financial_stress}/5, which is a high-priority socioeconomic signal that may impair focus and academic engagement."
    elif midterm_val < 50:
        profile_context = f"The student's midterm score of {midterm_val:.1f} indicates significant academic difficulty and warrants early targeted support."
    elif attendance_val < 75:
        profile_context = f"An attendance rate of {attendance_val:.1f}% falls below the critical 75% threshold, suggesting potential disengagement from coursework."
    elif sleep_val < 5.5:
        profile_context = f"The student's average sleep of {sleep_val:.1f} hours per night is below the healthy threshold, which may impair cognitive function and exam performance."
    elif firstgen == 1:
        profile_context = "As a first-generation university student, this individual may benefit from additional navigational support and mentorship resources."
    else:
        profile_context = f"The student demonstrates a midterm score of {midterm_val:.1f} and {attendance_val:.1f}% attendance, indicating engaged academic participation."

    if is_deferred:
        narrative = (
            f"### 🎯 Academic Advisor Verdict: {priority_tier}\n"
            f"**Recommended Action:** {action_rec}\n\n"
            f"The model's calibrated priority probability is **{priority_score:.3f}**, which falls into the uncertainty band (0.45–0.55). "
            f"Under strict Responsible AI governance, automated triage is withheld to eliminate algorithmic bias. "
            f"{profile_context} Competing signals warrant qualitative human evaluation before any intervention is recommended.\n\n"
            f"#### 📊 Signal Breakdown & Strengths\n"
            f"• **Primary Stress Signals:** {', '.join(pos_signals) if pos_signals else 'Balanced academic parameters'}\n"
            f"• **Protective Academic Buffers:** {', '.join(neg_signals) if neg_signals else 'Ongoing engagement'}\n\n"
            f"#### 🤝 Recommended Voluntary Roadmap\n"
            + ("\n".join(res_names) if res_names else "• Standard academic advising touchpoints (voluntary).\n") +
            f"\n\n#### 💬 Mentor Conversation Starters\n"
            f"1. *\"How are you managing your schedule between lectures and assignments this semester?\"*\n"
            f"2. *\"Would you like to review optional campus academic support resources together during our check-in?\"*"
        )
    elif priority_score >= 0.70:
        narrative = (
            f"### 🎯 Academic Advisor Verdict: {priority_tier}\n"
            f"**Recommended Action:** {action_rec} (Initiate within 5 business days)\n\n"
            f"The statistical model assigned a high calibrated priority score of **{priority_score:.3f}**. "
            f"Correlational signals indicate concurrent academic and wellness pressures, driven by {', '.join(pos_signals) if pos_signals else 'low assignment completion and attendance drops'}. "
            f"{profile_context}\n\n"
            f"#### 📊 Signal Breakdown & Strengths\n"
            f"• **Elevated Pressure Signals:** {', '.join(pos_signals) if pos_signals else 'Low midterm scores and submission rates'}\n"
            f"• **Protective Academic Buffers:** {', '.join(neg_signals) if neg_signals else 'Active enrollment and baseline LMS engagement'}\n\n"
            f"#### 🤝 Recommended Voluntary Roadmap\n"
            + ("\n".join(res_names) if res_names else "• Voluntary academic advising check-in.\n") +
            f"\n\n#### 💬 Mentor Conversation Starters\n"
            f"1. *\"I noticed some signals this semester that made me want to check in — how are you finding the balance between studies and other commitments?\"*\n"
            f"2. *\"Would you be open to exploring any optional campus support resources to ease the semester load?\"*"
        )
    elif priority_score >= 0.55:
        narrative = (
            f"### 🎯 Academic Advisor Verdict: {priority_tier}\n"
            f"**Recommended Action:** {action_rec}\n\n"
            f"The student presents a calibrated score of **{priority_score:.3f}**, reflecting moderate academic strain balanced by noticeable strengths. "
            f"{profile_context} Primary signals elevating support likelihood include {', '.join(pos_signals) if pos_signals else 'moderate difficulty indicators'}, "
            f"effectively moderated by protective indicators like {', '.join(neg_signals) if neg_signals else 'regular attendance and engagement'}.\n\n"
            f"#### 📊 Signal Breakdown & Strengths\n"
            f"• **Contributing Pressure Signals:** {', '.join(pos_signals) if pos_signals else 'Moderate stress indicators'}\n"
            f"• **Protective Academic Buffers:** {', '.join(neg_signals) if neg_signals else 'Consistent baseline work'}\n\n"
            f"#### 🤝 Recommended Voluntary Roadmap\n"
            + ("\n".join(res_names) if res_names else "• Standard voluntary academic advising touchpoints.\n") +
            f"\n\n#### 💬 Mentor Conversation Starters\n"
            f"1. *\"How are your studies going this semester — is there anything on your plate that feels harder to manage?\"*\n"
            f"2. *\"Would you like to explore any of the voluntary academic support resources available on campus?\"*"
        )
    else:
        narrative = (
            f"### 🎯 Academic Advisor Verdict: {priority_tier}\n"
            f"**Recommended Action:** {action_rec}\n\n"
            f"With a calibrated score of **{priority_score:.3f}**, this student demonstrates robust academic momentum. "
            f"{profile_context} The model observes dominant protective signals such as {', '.join(neg_signals) if neg_signals else 'strong completion rates and regular attendance'}, "
            f"indicating high academic resilience.\n\n"
            f"#### 📊 Signal Breakdown & Strengths\n"
            f"• **Protective Academic Buffers:** {', '.join(neg_signals) if neg_signals else 'High completion rate and strong engagement'}\n"
            f"• **Minor Load Indicators:** {', '.join(pos_signals) if pos_signals else 'None observed'}\n\n"
            f"#### 🤝 Recommended Voluntary Roadmap\n"
            + ("\n".join(res_names) if res_names else "• Standard campus academic resources remain open.\n") +
            f"\n\n#### 💬 Mentor Conversation Starters\n"
            f"1. *\"Your academic pace looks strong this semester — are you interested in research projects, internships, or leadership opportunities on campus?\"*"
        )

    # Validate the fallback text
    report = validate_explanation(narrative, shap_explanation, matched_resources)
    safe_text = sanitise_explanation(narrative, report)

    return {
        "student_id": student_id,
        "priority_score": round(priority_score, 3),
        "priority_tier": priority_tier,
        "action_recommendation": action_rec,
        "explanation": safe_text,
        "raw_explanation": narrative,
        "prompt": "(fallback prioritization)",
        "is_deferred": is_deferred,
        "deferral_reason": deferral_reason,
        "matched_resources": matched_resources,
        "safety_report": report,
        "success": False,
        "error": error_msg,
    }


def batch_prioritize_students_with_llm(
    student_records: List[Dict],
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    base_url: str = cfg.LLM_BASE_URL,
    api_key: str = cfg.LLM_API_KEY,
    model: str = cfg.LLM_MODEL_NAME,
) -> Dict[str, object]:
    """
    Systematically processes each and every student in the cohort using the local LLM.
    Guarantees that every student is inspected individually before compiling cohort results.
    """
    evaluations: Dict[str, Dict] = {}
    high_count = 0
    mod_count = 0
    low_count = 0
    defer_count = 0

    total = len(student_records)
    logger.info("Starting batch LLM prioritization across %d students.", total)

    for idx, rec in enumerate(student_records):
        sid = rec["student_id"]
        if progress_callback:
            progress_callback(idx + 1, total, sid)

        res = prioritize_student_with_llm(
            student_id=sid,
            priority_score=rec.get("priority_score", 0.0),
            shap_explanation=rec.get("shap_explanation", {}),
            matched_resources=rec.get("matched_resources", []),
            is_deferred=rec.get("is_deferred", False),
            deferral_reason=rec.get("deferral_reason"),
            raw_features=rec.get("raw_features"),
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        evaluations[sid] = res

        tier = res["priority_tier"]
        if "High" in tier:
            high_count += 1
        elif "Moderate" in tier:
            mod_count += 1
        elif "Low" in tier:
            low_count += 1
        else:
            defer_count += 1

    summary = {
        "total_students": total,
        "high_priority_count": high_count,
        "moderate_priority_count": mod_count,
        "low_priority_count": low_count,
        "deferred_count": defer_count,
        "evaluations": evaluations,
    }
    return summary


def generate_cohort_prioritization_summary(
    batch_summary: Dict[str, object],
) -> str:
    """
    Generate an executive synthesis across all prioritized students for academic advisors.
    """
    total = batch_summary.get("total_students", 0)
    high = batch_summary.get("high_priority_count", 0)
    mod = batch_summary.get("moderate_priority_count", 0)
    low = batch_summary.get("low_priority_count", 0)
    deferred = batch_summary.get("deferred_count", 0)

    pct_high = (high / total * 100) if total else 0
    pct_mod = (mod / total * 100) if total else 0
    pct_defer = (deferred / total * 100) if total else 0
    pct_low = (low / total * 100) if total else 0

    return (
        f"### 🎓 Cohort-Wide Prioritization Summary (N = {total})\n\n"
        f"• **🔴 High Priority Outreach ({high} students / {pct_high:.1f}%):** Multiple acute load signals. Recommend early, voluntary advisor outreach.\n"
        f"• **🟡 Moderate Monitoring ({mod} students / {pct_mod:.1f}%):** Balanced signals. Recommend check-in during mid-semester review.\n"
        f"• **⚠️ Human Review Deferrals ({deferred} students / {pct_defer:.1f}%):** Ambiguous model signals within uncertainty band. Automated scores withheld to prevent misclassification.\n"
        f"• **🟢 Low Priority ({low} students / {pct_low:.1f}%):** Strong academic buffer indicators. Standard support resources available.\n\n"
        f"> **Advisory Principle:** All interventions require human advisor confirmation and student consent."
    )


# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    fake_shap = {
        "shap_values": {
            "semester": 0.12,
            "attendance_rate": -0.30,
            "study_hours_per_week": 0.18,
            "assignment_completion_rate": -0.25,
            "midterm_score": 0.40,
            "lms_interactions_per_week": -0.15,
            "financial_stress_level": 0.35,
            "sleep_hours_per_night": -0.10,
            "campus_engagement_score": -0.20,
            "first_generation_student": 0.22,
        },
        "feature_values": {
            "semester": 5,
            "attendance_rate": 65.0,
            "study_hours_per_week": 22.0,
            "assignment_completion_rate": 55.0,
            "midterm_score": 42.0,
            "lms_interactions_per_week": 3,
            "financial_stress_level": 4,
            "sleep_hours_per_night": 5.5,
            "campus_engagement_score": 3,
            "first_generation_student": 1,
        },
        "top_positive": [("midterm_score", 0.40), ("financial_stress_level", 0.35)],
        "top_negative": [("attendance_rate", -0.30), ("assignment_completion_rate", -0.25)],
    }
    fake_resources = [
        {
            "resource_name": "Time Management Workshop",
            "description": "Weekly scheduling workshop.",
            "trigger_signal": "High workload (SHAP +0.35)",
            "voluntary": "Yes",
        }
    ]

    result = generate_explanation(0.78, fake_shap, fake_resources)
    print(result["explanation"])
    if result["error"]:
        print(f"\nError: {result['error']}")
