"""
app.py — Direct Survey Upload & Student Support Prioritization Dashboard

Unified single-page Responsible AI application:
  • Upload Survey Data (CSV or Excel) & Get Immediate Prioritization Results
  • Manual single-student survey input form
  • Uncertainty & Deferral Screen for ambiguous / out-of-bounds inputs
  • Interactive SHAP Waterfall & Bar Charts for any student
  • Live Grounded Explanation via local Qwen (Ollama — no LM Studio needed)
  • Safety & Anti-Hallucination Validator
  • Approved Voluntary Support Resources with Advisor Approval toggles
  • MySQL history viewer

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Load .env file if present (MySQL credentials, LLM settings)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ── Local modules ────────────────────────────────────────────────────
import config as cfg
from data_engine import generate_synthetic_data, export_to_excel
from model_pipeline import (
    FEATURE_COLS,
    split_data,
    train_calibrated_model,
    evaluate_model,
    get_calibration_curve,
    save_models,
)
from uncertainty_engine import (
    validate_record,
    check_prediction_uncertainty,
    validate_and_screen,
    ValidationResult,
)
from shap_explainer import SHAPExplainerWrapper
from llm_explainer import (
    generate_explanation,
    check_llm_status,
    prioritize_student_with_llm,
    batch_prioritize_students_with_llm,
    generate_cohort_prioritization_summary,
)
from resource_lookup import lookup_resources, get_all_resources
from safety_validator import validate_explanation, sanitise_explanation
from database import (
    check_db_status,
    init_db,
    save_evaluation,
    save_batch_evaluations,
    get_saved_history,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Support Prioritization",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Hide any default Streamlit sidebar multi-page navigation bar
st.markdown(
    """
    <style>
    [data-testid="stSidebarNav"] {display: none;}
    .block-container {padding-top: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────
# COLUMN ALIASES FOR SURVEY UPLOAD
# ──────────────────────────────────────────────────────────────────────
COLUMN_ALIASES: Dict[str, List[str]] = {
    "semester": ["semester", "sem", "current_semester"],
    "attendance_rate": ["attendance_rate", "attendance", "attendance (%)"],
    "study_hours_per_week": ["study_hours_per_week", "study_hours", "hours_studied", "study hours"],
    "assignment_completion_rate": [
        "assignment_completion_rate", "assignment_completion",
        "completion_rate", "completion", "assignment completion (%)",
        "completion (%)", "assignment_completion (%)",
    ],
    "midterm_score": ["midterm_score", "midterm", "mid_score", "midterm score"],
    "lms_interactions_per_week": ["lms_interactions_per_week", "lms_interactions", "lms", "portal_interactions"],
    "financial_stress_level": ["financial_stress_level", "financial_stress", "stress_level", "stress"],
    "sleep_hours_per_night": ["sleep_hours_per_night", "sleep_hours", "sleep"],
    "campus_engagement_score": ["campus_engagement_score", "campus_engagement", "engagement_score", "engagement"],
    "first_generation_student": ["first_generation_student", "first_generation", "first_gen", "first gen"],
}


def normalize_survey_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], Optional[str]]:
    """
    Normalize uploaded DataFrame columns to canonical schema.
    Returns: (cleaned_df, missing_required_columns, student_id_col)
    """
    df_cleaned = df.copy()
    col_map = {col: str(col).strip().lower() for col in df_cleaned.columns}
    df_cleaned = df_cleaned.rename(columns=col_map)

    id_candidates = ["student_id", "id", "student id", "student_name", "name", "student"]
    student_id_col = None
    for cand in id_candidates:
        if cand in df_cleaned.columns:
            student_id_col = cand
            break

    rename_dict = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for col in df_cleaned.columns:
            if col in aliases or col == canonical:
                rename_dict[col] = canonical
                break

    df_cleaned = df_cleaned.rename(columns=rename_dict)

    missing = [f for f in FEATURE_COLS if f not in df_cleaned.columns]
    return df_cleaned, missing, student_id_col


def process_survey_dataframe(
    df: pd.DataFrame,
    calibrated_model,
    student_id_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run uncertainty checks and calibrated inference across all uploaded rows.
    """
    results = []
    for idx, row in df.iterrows():
        sid = (
            str(row[student_id_col])
            if student_id_col and student_id_col in row and pd.notna(row[student_id_col])
            else f"Student #{idx + 1}"
        )

        record_dict = {f: row.get(f) for f in FEATURE_COLS}
        val_res = validate_record(record_dict)

        if not val_res.is_valid:
            results.append({
                "student_id": sid,
                "priority_score": None,
                "status": "❌ Invalid Input",
                "issues": "; ".join(val_res.issues),
                "is_deferred": True,
                **record_dict,
            })
            continue

        row_feat = pd.DataFrame([record_dict])[FEATURE_COLS]
        prob = float(calibrated_model.predict_proba(row_feat)[0, 1])

        unc = check_prediction_uncertainty(prob)
        if unc.deferred:
            status = cfg.DEFERRAL_FLAG
            is_deferred = True
            issue = unc.deferral_reason
        elif prob >= 0.70:
            status = "🔴 High Priority"
            is_deferred = False
            issue = "Requires proactive outreach"
        elif prob >= 0.55:
            status = "🟡 Moderate Priority"
            is_deferred = False
            issue = "Monitor progress"
        else:
            status = "🟢 Low Priority"
            is_deferred = False
            issue = "Standard check-in"

        results.append({
            "student_id": sid,
            "priority_score": round(prob, 3),
            "status": status,
            "issues": issue,
            "is_deferred": is_deferred,
            **record_dict,
        })

    return pd.DataFrame(results)


# ──────────────────────────────────────────────────────────────────────
# INITIALISE PIPELINE (cached per session)
# ──────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔧 Initializing pipeline & ML models…")
def init_pipeline():
    """
    Generate synthetic data, train + calibrate model, initialise SHAP explainer.
    """
    df = generate_synthetic_data()
    X_train, X_test, y_train, y_test = split_data(df)
    calibrated_model, base_model = train_calibrated_model(X_train, y_train)

    base_metrics = evaluate_model(base_model, X_test, y_test, label="LogisticRegression-raw")
    cal_metrics = evaluate_model(calibrated_model, X_test, y_test, label="Calibrated")

    frac_pos, mean_pred = get_calibration_curve(calibrated_model, X_test, y_test)
    shap_wrapper = SHAPExplainerWrapper(base_model, X_background=X_train)

    return {
        "df": df,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "calibrated_model": calibrated_model,
        "base_model": base_model,
        "base_metrics": base_metrics,
        "cal_metrics": cal_metrics,
        "frac_pos": frac_pos,
        "mean_pred": mean_pred,
        "shap_wrapper": shap_wrapper,
    }


pipe = init_pipeline()

# ──────────────────────────────────────────────────────────────────────
# SIDEBAR: SYSTEM STATUS & LOCAL LLM
# ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=60)
    st.title("🎓 RAI Student Support")
    st.caption("Responsible AI Prioritization Pipeline")

    st.divider()
    st.subheader("🤖 Local Qwen LLM")
    llm_info = check_llm_status()
    if llm_info["online"]:
        provider = llm_info.get("provider", "Local Qwen (Ollama)")
        st.success(f"🟢 Connected — {provider}")
        available_models = list(llm_info["models"]) if llm_info["models"] else []
        if cfg.LLM_MODEL_NAME not in available_models and cfg.LLM_MODEL_NAME:
            available_models.append(cfg.LLM_MODEL_NAME)
        
        if available_models:
            default_idx = (
                available_models.index(cfg.LLM_MODEL_NAME)
                if cfg.LLM_MODEL_NAME in available_models
                else 0
            )
            selected_model = st.selectbox(
                "Active Model",
                options=available_models,
                index=default_idx,
            )
        else:
            selected_model = st.text_input("Active Model", value=cfg.LLM_MODEL_NAME)
    else:
        st.warning("⚪ Local Qwen Offline")
        selected_model = st.text_input("Configured Model Tag", value=cfg.LLM_MODEL_NAME, help="Ollama model name (e.g. qwen2.5:3b, qwen2.5:latest)")
        st.caption("*(Deterministic fallback active until Ollama is started)*")
        with st.expander("How to start Ollama"):
            st.code("ollama serve\nollama pull qwen2.5:3b", language="bash")

    st.divider()
    st.subheader("🗄️ MySQL Database")
    db_info = check_db_status()
    if db_info["connected"]:
        st.success(f"🟢 Connected to `{db_info['database']}`")
        st.caption(f"Table: `{db_info['table']}` — {db_info['total_records']} saved records")
    else:
        st.warning("⚪ MySQL Offline")
        st.caption(f"Error: {db_info.get('error', 'Unknown')}")
        st.caption("Predictions will not be saved to MySQL.")

    st.divider()
    st.markdown(
        """
        > **⚠️ Responsible AI Guardrails**
        >
        > • **Synthetic Data Only:** Prototypes exclusively.  
        > • **Advisory Only:** Never for penalty or diagnosis.  
        > • **Voluntary:** All interventions require advisor consent.  
        > • **Non-Causal:** SHAP attributions reflect correlations.
        """
    )


# ──────────────────────────────────────────────────────────────────────
# MAIN PAGE: UPLOAD SURVEY DATA & INSTANT RESULTS
# ──────────────────────────────────────────────────────────────────────
st.title("🎓 Student Support Prioritization Pipeline")
st.markdown(
    "Upload student survey responses to calculate **calibrated priority scores**, "
    "identify **uncertainty deferrals**, inspect **SHAP factor attributions**, "
    "and generate **grounded AI explanations** via local Qwen."
)

# ── Tabs: Upload vs Manual Entry ─────────────────────────────────────
tab_upload, tab_manual, tab_history = st.tabs(["📂 Upload Survey File", "✏️ Single Student Form", "📜 Saved History (MySQL)"])

# ── File Upload Tab ───────────────────────────────────────────────────
with tab_upload:
    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        uploaded_file = st.file_uploader(
            "Upload Survey File (CSV or Excel)",
            type=["csv", "xlsx", "xls"],
            help="Columns required: semester, attendance_rate, study_hours_per_week, assignment_completion_rate, midterm_score, lms_interactions_per_week, financial_stress_level, sleep_hours_per_night, campus_engagement_score, first_generation_student",
        )

    with col_up2:
        st.markdown("**Sample Templates & Test Data**")
        sample_csv_path = Path("sample_survey_template.csv")
        if sample_csv_path.exists():
            with open(sample_csv_path, "rb") as f:
                st.download_button(
                    "📥 Download Survey Template (CSV)",
                    data=f.read(),
                    file_name="sample_survey_template.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        load_sample = st.button("🧪 Load Sample Survey Data (25 Students)", use_container_width=True)

# ── Manual Single-Student Survey Tab ─────────────────────────────────
with tab_manual:
    st.markdown("### Enter a single student's survey responses")
    st.caption("All fields are required. Results appear below after clicking **Evaluate**.")

    with st.form("manual_survey_form"):
        fc1, fc2 = st.columns(2)
        with fc1:
            manual_sid = st.text_input("Student ID (optional)", value="Student-001", help="Any identifier")
            manual_semester = st.slider(
                "Current Semester (1–8)", min_value=1, max_value=8, value=4,
                help="Which semester is the student currently in?"
            )
            manual_attendance = st.number_input(
                "Attendance Rate (%)", min_value=40.0, max_value=100.0, value=85.0, step=1.0,
                help="Percentage of classes attended"
            )
            manual_study = st.number_input(
                "Study Hours per Week", min_value=2.0, max_value=40.0, value=18.0, step=0.5,
                help="Number of hours spent studying per week"
            )
            manual_completion = st.number_input(
                "Assignment Completion Rate (%)", min_value=20.0, max_value=100.0, value=80.0, step=1.0,
                help="Percentage of assignments completed"
            )
            manual_midterm = st.number_input(
                "Midterm Score", min_value=20.0, max_value=100.0, value=70.0, step=0.5,
                help="Student's midterm examination score"
            )
        with fc2:
            manual_lms = st.number_input(
                "LMS Interactions per Week", min_value=0, max_value=50, value=20, step=1,
                help="Number of interactions with the Learning Management System per week"
            )
            manual_financial = st.slider(
                "Financial Stress Level (1–5)", min_value=1, max_value=5, value=2,
                help="1 = No stress, 5 = Severe financial stress"
            )
            manual_sleep = st.number_input(
                "Sleep Hours per Night", min_value=3.0, max_value=10.0, value=7.0, step=0.5,
                help="Average number of hours the student sleeps per night"
            )
            manual_engagement = st.slider(
                "Campus Engagement Score (1–10)", min_value=1, max_value=10, value=6,
                help="Level of participation in campus activities and clubs"
            )
            manual_firstgen = st.radio(
                "First Generation Student", options=[0, 1], index=0,
                format_func=lambda x: "✅ Yes — First Generation (1)" if x == 1 else "❌ No (0)",
                help="Is this student the first in their family to attend university?"
            )
        manual_submit = st.form_submit_button("⚡ Evaluate Student", type="primary", use_container_width=True)

    if manual_submit:
        manual_record = {
            "semester": manual_semester,
            "attendance_rate": manual_attendance,
            "study_hours_per_week": manual_study,
            "assignment_completion_rate": manual_completion,
            "midterm_score": manual_midterm,
            "lms_interactions_per_week": manual_lms,
            "financial_stress_level": manual_financial,
            "sleep_hours_per_night": manual_sleep,
            "campus_engagement_score": manual_engagement,
            "first_generation_student": manual_firstgen,
        }
        val_res = validate_and_screen(manual_record)

        if not val_res.is_valid:
            st.error(f"❌ Invalid input: {'; '.join(val_res.issues)}")
        else:
            row_feat_df = pd.DataFrame([manual_record])[FEATURE_COLS]
            prob = float(pipe["calibrated_model"].predict_proba(row_feat_df)[0, 1])
            is_deferred = val_res.deferred or (0.45 <= prob <= 0.55)

            if is_deferred:
                status = cfg.DEFERRAL_FLAG
            elif prob >= 0.70:
                status = "🔴 High Priority"
            elif prob >= 0.55:
                status = "🟡 Moderate Priority"
            else:
                status = "🟢 Low Priority"

            # Metrics row
            m_c1, m_c2, m_c3 = st.columns(3)
            m_c1.metric("Student ID", manual_sid)
            m_c2.metric("Calibrated Score", f"{prob:.3f}")
            m_c3.metric("Status", status)

            if is_deferred:
                st.warning(f"⚠️ **Human Review Required:** {val_res.deferral_reason}")

            # SHAP explanation
            shap_res = pipe["shap_wrapper"].explain_record(row_feat_df)
            shap_obj = pipe["shap_wrapper"].get_shap_explanation_object(row_feat_df)
            matched_res = lookup_resources(shap_res)

            st.markdown("#### SHAP Feature Attribution")
            sv_tab1, sv_tab2 = st.tabs(["Waterfall Chart", "Bar Chart"])
            with sv_tab1:
                shap.plots.waterfall(shap_obj[0], show=False)
                st.pyplot(plt.gcf())
                plt.close("all")
            with sv_tab2:
                fig_b, ax_b = plt.subplots(figsize=(8, 3.2))
                shap_vals = shap_res["shap_values"]
                feats = list(shap_vals.keys())
                vals = [shap_vals[f] for f in feats]
                dnames = [cfg.FEATURE_DISPLAY_NAMES.get(f, f) for f in feats]
                colors = ["#EF5350" if v > 0 else "#4CAF50" for v in vals]
                sidx = np.argsort(np.abs(vals))
                ax_b.barh([dnames[i] for i in sidx], [vals[i] for i in sidx], color=[colors[i] for i in sidx])
                ax_b.set_xlabel("SHAP value (logit space)")
                ax_b.set_title("Feature Contributions")
                ax_b.grid(axis="x", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_b)
                plt.close(fig_b)

            # LLM Explanation
            st.markdown("#### 💬 Grounded LLM Explanation")
            with st.spinner(f"Generating explanation via {selected_model}…"):
                llm_res = prioritize_student_with_llm(
                    student_id=manual_sid,
                    priority_score=prob,
                    shap_explanation=shap_res,
                    matched_resources=matched_res,
                    is_deferred=is_deferred,
                    deferral_reason=val_res.deferral_reason,
                    raw_features=manual_record,
                    model=selected_model,
                )
            safety_rep = llm_res.get("safety_report")
            if safety_rep is not None and hasattr(safety_rep, "passed") and not safety_rep.passed:
                st.error(f"⚠️ {safety_rep.summary}")
            else:
                st.success("✅ Safety & Grounding Verified")

            if not llm_res.get("success"):
                st.warning("⚠️ Qwen offline — showing deterministic fallback.")
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(llm_res["explanation"])

            # Resources
            if matched_res:
                st.markdown("#### 📚 Recommended Voluntary Support Resources")
                for res in matched_res:
                    with st.container(border=True):
                        st.markdown(f"**{res['resource_name']}**")
                        st.write(res["description"])
                        st.caption(f"Signal Trigger: {res['trigger_signal']}")
            else:
                st.info("No specific resources triggered for this student's profile.")

            # Save to MySQL
            if st.button("💾 Save to MySQL", key="manual_save"):
                db_rec = {
                    "student_id": manual_sid,
                    **manual_record,
                    "priority_score": prob,
                    "status": status,
                    "is_deferred": is_deferred,
                    "deferral_reason": val_res.deferral_reason or "",
                    "shap_attributions": shap_res.get("shap_values", {}),
                    "recommended_resources": matched_res,
                    "llm_priority_tier": llm_res.get("priority_tier"),
                    "llm_action": llm_res.get("action_recommendation"),
                    "advisor_review": "⏳ Pending",
                    "advisor_notes": "",
                }
                ok, err = save_evaluation(db_rec)
                if ok:
                    st.success("✅ Saved to MySQL.")
                else:
                    st.error(f"MySQL error: {err}")

# ── History Tab ───────────────────────────────────────────────────────
with tab_history:
    st.markdown("### Saved Evaluation History from MySQL")
    st.caption("Shows the most recent 200 evaluations saved to the database.")
    if st.button("🔄 Load History", key="load_history_tab"):
        history_df = get_saved_history(limit=200)
        if history_df.empty:
            st.info("No saved history found in MySQL. Connect MySQL and save some evaluations first.")
        else:
            st.dataframe(history_df, use_container_width=True, height=400)
            st.caption(f"Showing {len(history_df)} most recent records.")

# ── Load Data ─────────────────────────────────────────────────────────
if "uploaded_data" not in st.session_state:
    st.session_state["uploaded_data"] = None

with tab_upload:
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_loaded = pd.read_csv(uploaded_file)
            else:
                df_loaded = pd.read_excel(uploaded_file)
            st.session_state["uploaded_data"] = df_loaded
            st.success(f"Loaded `{uploaded_file.name}` with {len(df_loaded)} records.")
        except Exception as exc:
            st.error(f"Error reading uploaded file: {exc}")
    elif load_sample:
        if sample_csv_path.exists():
            st.session_state["uploaded_data"] = pd.read_csv(sample_csv_path)
            st.info("Loaded sample survey dataset (25 student records).")

df_raw: Optional[pd.DataFrame] = st.session_state.get("uploaded_data")

# ── Process & Show Results ───────────────────────────────────────────
if df_raw is not None:
    cleaned_df, missing_cols, sid_col = normalize_survey_columns(df_raw)

    if missing_cols:
        st.error(
            f"Missing required survey columns: **{', '.join(missing_cols)}**. "
            f"Please ensure your dataset contains: `{', '.join(FEATURE_COLS)}`."
        )
        st.write("Columns detected in your file:", list(df_raw.columns))
    else:
        with st.spinner("⚡ Running calibration & uncertainty deferral engine…"):
            processed_df = process_survey_dataframe(
                cleaned_df,
                pipe["calibrated_model"],
                student_id_col=sid_col,
            )

        # Initialize session review tracking
        if "advisor_reviews" not in st.session_state:
            st.session_state["advisor_reviews"] = {}
        if "selected_student_id" not in st.session_state:
            st.session_state["selected_student_id"] = None
        if "llm_prioritizations" not in st.session_state:
            st.session_state["llm_prioritizations"] = {}
        if "cohort_synthesis" not in st.session_state:
            st.session_state["cohort_synthesis"] = None

        # Add advisor status & LLM prioritization to the dataframe
        processed_df["advisor_review"] = processed_df["student_id"].apply(
            lambda sid: st.session_state["advisor_reviews"].get(sid, {}).get("status", "⏳ Pending")
        )
        processed_df["llm_priority"] = processed_df["student_id"].apply(
            lambda sid: st.session_state["llm_prioritizations"].get(sid, {}).get("priority_tier", "⚪ Pending LLM")
        )
        processed_df["llm_action"] = processed_df["student_id"].apply(
            lambda sid: st.session_state["llm_prioritizations"].get(sid, {}).get("action_recommendation", "—")
        )

        # ── KPI Summary Cards ────────────────────────────────────────
        st.divider()
        st.subheader("📊 Prioritization & Review Summary")

        total_count = len(processed_df)
        high_count = (processed_df["status"] == "🔴 High Priority").sum()
        mod_count = (processed_df["status"] == "🟡 Moderate Priority").sum()
        low_count = (processed_df["status"] == "🟢 Low Priority").sum()
        defer_count = (processed_df["status"] == cfg.DEFERRAL_FLAG).sum()
        llm_completed_count = sum(1 for sid in processed_df["student_id"] if sid in st.session_state["llm_prioritizations"])
        reviewed_count = sum(
            1 for sid in processed_df["student_id"]
            if st.session_state["advisor_reviews"].get(sid, {}).get("status", "⏳ Pending") != "⏳ Pending"
        )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Surveyed", total_count)
        m2.metric("🔴 High Priority", high_count)
        m3.metric("🟡 Moderate Priority", mod_count)
        m4.metric("🟢 Low Priority", low_count)
        m5.metric("⚠️ Needs Review", defer_count)
        m6.metric("🤖 LLM Evaluated", f"{llm_completed_count}/{total_count}")

        # ── Batch Local LLM Prioritization Panel ─────────────────────
        st.divider()
        with st.container(border=True):
            b_col1, b_col2 = st.columns([3, 1])
            with b_col1:
                st.subheader("🤖 Local LLM Cohort Prioritization Engine")
                st.markdown(
                    f"Instruct the local LLM (`{selected_model}`) to systematically evaluate **each and every student individually** "
                    f"before answering or compiling cohort triage. The LLM grounds each assessment strictly in verified numerical "
                    f"features, uncertainty boundaries, non-causal SHAP signals, and approved voluntary resources.\n\n"
                    f"**Current Status:** `{llm_completed_count}/{total_count}` students thoroughly evaluated by local LLM."
                )
            with b_col2:
                st.markdown("&nbsp;")
                run_batch_llm = st.button(
                    "⚡ Prioritize All Students via LLM",
                    type="primary",
                    use_container_width=True,
                    help="Iterate through each and every student properly using the local LLM",
                )

            if run_batch_llm:
                progress_bar = st.progress(0.0)
                status_placeholder = st.empty()

                records_to_process = []
                for _, row_item in processed_df.iterrows():
                    sid_item = row_item["student_id"]
                    if row_item["status"] == "❌ Invalid Input":
                        continue
                    row_feat_df = pd.DataFrame([row_item[FEATURE_COLS].to_dict()])
                    shap_item = pipe["shap_wrapper"].explain_record(row_feat_df)
                    res_item = lookup_resources(shap_item)
                    records_to_process.append({
                        "student_id": sid_item,
                        "priority_score": row_item["priority_score"] if pd.notna(row_item["priority_score"]) else 0.0,
                        "shap_explanation": shap_item,
                        "matched_resources": res_item,
                        "is_deferred": row_item["is_deferred"],
                        "deferral_reason": row_item.get("issues") if row_item["is_deferred"] else None,
                        "raw_features": row_item[FEATURE_COLS].to_dict(),
                    })

                def _batch_prog(curr, tot, sid):
                    progress_bar.progress(curr / tot)
                    status_placeholder.info(f"🔍 Local LLM thoroughly evaluating **{sid}** ({curr}/{tot})…")

                batch_summary = batch_prioritize_students_with_llm(
                    records_to_process,
                    progress_callback=_batch_prog,
                    model=selected_model,
                )

                st.session_state["llm_prioritizations"].update(batch_summary["evaluations"])
                st.session_state["cohort_synthesis"] = generate_cohort_prioritization_summary(batch_summary)
                status_placeholder.success(f"✅ Local LLM evaluated all {len(records_to_process)} students properly!")
                st.rerun()

        if st.session_state.get("cohort_synthesis"):
            with st.expander("📊 Local LLM Cohort Prioritization Brief", expanded=True):
                st.markdown(st.session_state["cohort_synthesis"])

        # ── Filterable Results Table ─────────────────────────────────
        st.divider()
        st.subheader("📋 Scored Survey Results")
        st.caption("💡 **Tip:** Click any student row in the table below to open their deep-dive review immediately.")

        filter_col1, filter_col2, filter_col3 = st.columns([2, 2, 1])
        with filter_col1:
            all_statuses = processed_df["status"].unique().tolist()
            selected_statuses = st.multiselect(
                "Filter by Model Status",
                options=all_statuses,
                default=all_statuses,
            )
        with filter_col2:
            score_filter = st.slider(
                "Filter Priority Score Range",
                0.0, 1.0, (0.0, 1.0), 0.01,
            )
        with filter_col3:
            st.markdown("&nbsp;")
            # Export with advisor decisions & LLM prioritization
            export_df = processed_df.copy()
            export_df["advisor_notes"] = export_df["student_id"].apply(
                lambda sid: st.session_state["advisor_reviews"].get(sid, {}).get("notes", "")
            )
            export_df["llm_priority_tier"] = export_df["student_id"].apply(
                lambda sid: st.session_state["llm_prioritizations"].get(sid, {}).get("priority_tier", "Not evaluated")
            )
            export_df["llm_action_recommendation"] = export_df["student_id"].apply(
                lambda sid: st.session_state["llm_prioritizations"].get(sid, {}).get("action_recommendation", "Not evaluated")
            )
            export_df["llm_grounded_explanation"] = export_df["student_id"].apply(
                lambda sid: st.session_state["llm_prioritizations"].get(sid, {}).get("explanation", "Not evaluated")
            )
            export_df["llm_recommended_resources"] = export_df["student_id"].apply(
                lambda sid: ", ".join(r["resource_name"] for r in st.session_state["llm_prioritizations"].get(sid, {}).get("matched_resources", []))
            )

            export_buf = BytesIO()
            export_df.to_excel(export_buf, index=False, engine="openpyxl")
            st.download_button(
                "📥 Export Report (.xlsx)",
                data=export_buf.getvalue(),
                file_name="prioritized_survey_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        score_mask = (
            (processed_df["priority_score"].isna()) |
            ((processed_df["priority_score"] >= score_filter[0]) & (processed_df["priority_score"] <= score_filter[1]))
        )
        filtered_df = processed_df[
            (processed_df["status"].isin(selected_statuses)) & score_mask
        ].reset_index(drop=True)

        selection = st.dataframe(
            filtered_df,
            use_container_width=True,
            height=340,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "llm_priority": st.column_config.TextColumn(
                    "LLM Priority Tier",
                    help="Grounded prioritization assigned by local LLM",
                ),
                "llm_action": st.column_config.TextColumn(
                    "LLM Action",
                    help="Advising action recommended by local LLM",
                ),
                "advisor_review": st.column_config.TextColumn(
                    "Advisor Status",
                    help="Review decision recorded by academic advisor",
                ),
                "priority_score": st.column_config.ProgressColumn(
                    "Calibrated Score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
                "semester": st.column_config.NumberColumn("Semester", format="%d"),
                "attendance_rate": st.column_config.NumberColumn("Attendance %", format="%.1f%%"),
                "study_hours_per_week": st.column_config.NumberColumn("Study Hrs/Wk", format="%.1f"),
                "assignment_completion_rate": st.column_config.NumberColumn("Completion %", format="%.1f%%"),
                "midterm_score": st.column_config.NumberColumn("Midterm Score", format="%.1f"),
                "lms_interactions_per_week": st.column_config.NumberColumn("LMS/Wk", format="%d"),
                "financial_stress_level": st.column_config.NumberColumn("Fin. Stress (1-5)", format="%d"),
                "sleep_hours_per_night": st.column_config.NumberColumn("Sleep Hrs", format="%.1f"),
                "campus_engagement_score": st.column_config.NumberColumn("Engagement (1-10)", format="%d"),
                "first_generation_student": st.column_config.NumberColumn("First Gen (0/1)", format="%d"),
            },
        )

        # Update active student from table row selection if clicked
        if selection and selection.selection and selection.selection.rows:
            clicked_idx = selection.selection.rows[0]
            if clicked_idx < len(filtered_df):
                st.session_state["selected_student_id"] = filtered_df.iloc[clicked_idx]["student_id"]

        st.caption(f"Displaying {len(filtered_df)} of {total_count} records.")

        # ── Single-Student Deep-Dive & Review Station ────────────────
        st.divider()
        st.subheader("🔍 Student Review Station")
        st.markdown(
            "Examine contributing signals, receive the grounded AI explanation, "
            "select voluntary resources, and record your advisor review decision."
        )

        valid_students = processed_df[processed_df["status"] != "❌ Invalid Input"]
        if not valid_students.empty:
            student_list = valid_students["student_id"].tolist()
            status_map = dict(zip(valid_students["student_id"], valid_students["status"]))
            score_map = dict(zip(valid_students["student_id"], valid_students["priority_score"]))

            # Ensure valid active student
            if (
                st.session_state["selected_student_id"] is None
                or st.session_state["selected_student_id"] not in student_list
            ):
                st.session_state["selected_student_id"] = student_list[0]

            curr_idx = student_list.index(st.session_state["selected_student_id"])

            # ── Fast Navigation Controls ─────────────────────────────
            nav_col1, nav_col2, nav_col3, nav_col4 = st.columns([1, 4, 1, 2])
            with nav_col1:
                if st.button("⬅️ Prev", use_container_width=True, disabled=(curr_idx == 0)):
                    st.session_state["selected_student_id"] = student_list[curr_idx - 1]
                    st.rerun()

            with nav_col2:
                def _format_student_label(sid: str) -> str:
                    s_stat = status_map.get(sid, "")
                    s_score = score_map.get(sid, 0.0)
                    a_stat = st.session_state["advisor_reviews"].get(sid, {}).get("status", "⏳ Pending")
                    return f"{sid} — {s_stat} (Score: {s_score:.2f}) | Review: {a_stat}"

                selected_student_id = st.selectbox(
                    "Select Student to Review",
                    options=student_list,
                    index=curr_idx,
                    format_func=_format_student_label,
                    label_visibility="collapsed",
                )
                if selected_student_id != st.session_state["selected_student_id"]:
                    st.session_state["selected_student_id"] = selected_student_id
                    st.rerun()

            with nav_col3:
                if st.button("Next ➡️", use_container_width=True, disabled=(curr_idx == len(student_list) - 1)):
                    st.session_state["selected_student_id"] = student_list[curr_idx + 1]
                    st.rerun()

            with nav_col4:
                # Find next student needing review or high priority
                next_flagged_idx = None
                for i in range(curr_idx + 1, len(student_list)):
                    sid_cand = student_list[i]
                    if (
                        status_map.get(sid_cand) in ["🔴 High Priority", cfg.DEFERRAL_FLAG]
                        or st.session_state["advisor_reviews"].get(sid_cand, {}).get("status", "⏳ Pending") == "⏳ Pending"
                    ):
                        next_flagged_idx = i
                        break
                if st.button(
                    "⚡ Next Unreviewed / Flagged",
                    use_container_width=True,
                    disabled=(next_flagged_idx is None),
                    help="Jump to the next student flagged by the model or pending advisor review",
                ):
                    st.session_state["selected_student_id"] = student_list[next_flagged_idx]
                    st.rerun()

            # Active Student Record
            selected_student_id = st.session_state["selected_student_id"]
            student_row = valid_students[valid_students["student_id"] == selected_student_id].iloc[0]
            student_input_df = pd.DataFrame([student_row[FEATURE_COLS].to_dict()])

            # Top Student Status Bar
            sb1, sb2, sb3, sb4, sb5 = st.columns([1, 1, 1, 1, 1])
            with sb1:
                st.metric("Student ID", selected_student_id)
            with sb2:
                st.metric("Calibrated Score", f"{student_row['priority_score']:.3f}")
            with sb3:
                st.metric("Model Screening", student_row["status"])
            with sb4:
                cached_eval = st.session_state["llm_prioritizations"].get(selected_student_id)
                llm_tier_disp = cached_eval["priority_tier"] if cached_eval else "Pending"
                st.metric("LLM Priority", llm_tier_disp)
            with sb5:
                curr_adv_status = st.session_state["advisor_reviews"].get(selected_student_id, {}).get("status", "⏳ Pending")
                st.metric("Advisor Review", curr_adv_status)

            shap_result = pipe["shap_wrapper"].explain_record(student_input_df)
            shap_obj = pipe["shap_wrapper"].get_shap_explanation_object(student_input_df)
            matched_resources = lookup_resources(shap_result)

            st.markdown("##### Feature Attribution Signals (SHAP)")
            st.caption(
                "Calibrated probability-space attributions showing each factor's exact percentage contribution to the priority score. "
                "Correlational signals only — not permanent judgments or causal proof."
            )

            if shap_result.get("uses_prob"):
                c_base, c_out, c_shift = st.columns(3)
                with c_base:
                    st.metric("Population Baseline E[P]", f"{shap_result['base_value']*100:.1f}%")
                with c_out:
                    st.metric("Student Priority Score P", f"{student_row['priority_score']*100:.1f}%")
                with c_shift:
                    delta = (student_row['priority_score'] - shap_result['base_value']) * 100
                    st.metric("Net Cumulative Shift Δ", f"{delta:+.1f}%")

            v_tab1, v_tab2 = st.tabs(["Waterfall Chart (Probability Flow)", "Relative Factor Impact (%)"])
            with v_tab1:
                fig_w, ax_w = plt.subplots(figsize=(8, 4))
                shap.plots.waterfall(shap_obj[0], show=False)
                st.pyplot(plt.gcf())
                plt.close("all")

            with v_tab2:
                fig_b, ax_b = plt.subplots(figsize=(8, 3.2))
                shap_vals = shap_result["shap_values"]
                features = list(shap_vals.keys())
                values = [shap_vals[f] for f in features]
                display_names = [cfg.FEATURE_DISPLAY_NAMES.get(f, f) for f in features]
                colors = ["#EF5350" if v > 0 else "#4CAF50" for v in values]
                sorted_idx = np.argsort(np.abs(values))
                bars = ax_b.barh(
                    [display_names[i] for i in sorted_idx],
                    [values[i] for i in sorted_idx],
                    color=[colors[i] for i in sorted_idx],
                )
                x_label = "Probability Shift (% change in support likelihood)" if shap_result.get("uses_prob") else "SHAP value (contribution toward needs_support=1)"
                ax_b.set_xlabel(x_label)
                ax_b.set_title("Relative Contributing Factors & Protective Buffers")
                ax_b.grid(axis="x", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_b)
                plt.close(fig_b)

            st.markdown("##### 💬 Grounded Local LLM Prioritization & Narrative")
            st.caption(f"Evaluated by `{selected_model}` via local Qwen endpoint.")

            cached_eval = st.session_state["llm_prioritizations"].get(selected_student_id)
            if cached_eval is None:
                with st.spinner(f"Evaluating {selected_student_id} via {selected_model}…"):
                    cached_eval = prioritize_student_with_llm(
                        student_id=selected_student_id,
                        priority_score=student_row["priority_score"],
                        shap_explanation=shap_result,
                        matched_resources=matched_resources,
                        is_deferred=student_row["is_deferred"],
                        deferral_reason=student_row.get("issues") if student_row["is_deferred"] else None,
                        raw_features=student_row[FEATURE_COLS].to_dict(),
                        model=selected_model,
                    )
                    st.session_state["llm_prioritizations"][selected_student_id] = cached_eval

            safe_text = cached_eval["explanation"]
            safety_report = cached_eval["safety_report"]
            llm_success = cached_eval.get("success", False)

            if not llm_success:
                st.warning("⚠️ Local Qwen offline — displaying deterministic fallback narrative.")

            if safety_report.passed:
                st.success("✅ **Safety & Grounding Verified:** Zero stigmatizing terms, zero hallucinated resources.")
            else:
                st.error(f"⚠️ {safety_report.summary}")

            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(safe_text)

            st.markdown("##### 📚 Recommended Voluntary Support Resources")
            st.caption("All resources are optional and require human advisor approval.")
            if matched_resources:
                for idx_res, res in enumerate(matched_resources):
                    with st.container(border=True):
                        rc1, rc2 = st.columns([3, 1])
                        with rc1:
                            st.markdown(f"**{res['resource_name']}**")
                            st.write(res["description"])
                            st.caption(f"**Signal Trigger:** {res['trigger_signal']}")
                        with rc2:
                            st.toggle(
                                "Advisor Approved",
                                key=f"upload_appr_{selected_student_id}_{idx_res}",
                                help="Toggle to record advisor approval for outreach.",
                            )
            else:
                st.info("No specific resources triggered for this student's profile.")

            # ── Human Advisor Decision & Case Notes Panel ────────────
            st.markdown("##### ✍️ Human Advisor Review Decision")
            with st.container(border=True):
                curr_review = st.session_state["advisor_reviews"].get(selected_student_id, {})
                c_status = curr_review.get("status", "⏳ Pending")
                c_notes = curr_review.get("notes", "")

                decision_options = [
                    "⏳ Pending",
                    "✅ Approved for Voluntary Outreach",
                    "⏸️ Monitored (No Immediate Action)",
                    "⚠️ Referred to Academic Advisory Committee",
                ]
                d_idx = decision_options.index(c_status) if c_status in decision_options else 0

                dec_col1, dec_col2 = st.columns([1, 2])
                with dec_col1:
                    new_decision = st.selectbox(
                        "Action / Decision",
                        options=decision_options,
                        index=d_idx,
                        key=f"dec_select_{selected_student_id}",
                    )
                with dec_col2:
                    new_notes = st.text_input(
                        "Advisor Case Notes (Confidential)",
                        value=c_notes,
                        placeholder="e.g. Discussed with department chair; scheduling informal check-in...",
                        key=f"notes_input_{selected_student_id}",
                    )

                if new_decision != c_status or new_notes != c_notes:
                    st.session_state["advisor_reviews"][selected_student_id] = {
                        "status": new_decision,
                        "notes": new_notes,
                    }
                    st.rerun()

        # ── Save to MySQL & Saved History ────────────────────────────
        st.divider()
        st.subheader("💾 Save Results to MySQL")
        save_col1, save_col2 = st.columns([3, 1])
        with save_col1:
            st.markdown(
                "Save all current survey evaluations, predictions, uncertainty flags, "
                "SHAP attributions, recommendations, and advisor decisions to the MySQL database."
            )
        with save_col2:
            save_clicked = st.button(
                "💾 Save All to MySQL",
                type="primary",
                use_container_width=True,
            )
        if save_clicked:
            db_records = []
            for _, row_item in processed_df.iterrows():
                sid_item = row_item["student_id"]
                llm_eval = st.session_state["llm_prioritizations"].get(sid_item, {})
                adv = st.session_state["advisor_reviews"].get(sid_item, {})

                # Build SHAP attributions summary for storage
                shap_attr = None
                if row_item["status"] != "❌ Invalid Input":
                    try:
                        row_feat_df = pd.DataFrame([row_item[FEATURE_COLS].to_dict()])
                        shap_item = pipe["shap_wrapper"].explain_record(row_feat_df)
                        shap_attr = shap_item.get("shap_values", {})
                    except Exception:
                        shap_attr = {}

                matched_res = llm_eval.get("matched_resources", [])

                db_records.append({
                    "student_id": sid_item,
                    "semester": row_item.get("semester", 1),
                    "attendance_rate": row_item.get("attendance_rate", 0.0),
                    "study_hours_per_week": row_item.get("study_hours_per_week", 0.0),
                    "assignment_completion_rate": row_item.get("assignment_completion_rate", 0.0),
                    "midterm_score": row_item.get("midterm_score", 0.0),
                    "lms_interactions_per_week": row_item.get("lms_interactions_per_week", 0),
                    "financial_stress_level": row_item.get("financial_stress_level", 1),
                    "sleep_hours_per_night": row_item.get("sleep_hours_per_night", 0.0),
                    "campus_engagement_score": row_item.get("campus_engagement_score", 1),
                    "first_generation_student": row_item.get("first_generation_student", 0),
                    "priority_score": row_item.get("priority_score"),
                    "status": row_item.get("status", "Unknown"),
                    "is_deferred": row_item.get("is_deferred", False),
                    "issues": row_item.get("issues", ""),
                    "shap_attributions": shap_attr,
                    "recommended_resources": matched_res,
                    "llm_priority_tier": llm_eval.get("priority_tier"),
                    "llm_action": llm_eval.get("action_recommendation"),
                    "advisor_review": adv.get("status", "⏳ Pending"),
                    "advisor_notes": adv.get("notes", ""),
                })

            with st.spinner("Saving to MySQL..."):
                count, err = save_batch_evaluations(db_records)
            if err:
                st.error(f"MySQL save error: {err}")
            else:
                st.success(f"✅ Saved {count} record(s) to MySQL database.")

else:
    with tab_upload:
        st.info("👆 Upload a CSV or Excel survey file above, or click 'Load Sample Survey Data' to view prioritization results.")

