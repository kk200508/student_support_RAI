# 🎓 RAI Student Support Prioritization Pipeline

A **Responsible AI** college project demonstrating an end-to-end pipeline:

> **Synthetic Survey → Scikit-learn Logistic Regression → SHAP + Uncertainty → Local Qwen → Non-punitive Support → MySQL → Streamlit**

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Model | Scikit-learn Logistic Regression + Calibration |
| Explainability | SHAP LinearExplainer |
| Local LLM | Qwen via **Ollama** (runs on your laptop — no LM Studio) |
| Database | MySQL (via PyMySQL) |
| Dashboard | Streamlit |
| Data | Synthetic student survey data |

---

## Windows Setup Instructions

### 1. Prerequisites

- **Python 3.10+** — download from [python.org](https://www.python.org/downloads/)
- **MySQL** — download [MySQL Community Server](https://dev.mysql.com/downloads/mysql/) or [XAMPP](https://www.apachefriends.org/)
- **Ollama** — download from [ollama.com/download](https://ollama.com/download) (Windows installer available)

### 2. Clone / Open the Project

```
cd "C:\Users\YourName\Desktop\RAI final"
```

### 3. Create a Virtual Environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Set Up Environment Variables

Copy `.env.example` to `.env` and edit it:

```powershell
copy .env.example .env
notepad .env
```

Fill in your MySQL password and confirm LLM settings:

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password_here
MYSQL_DATABASE=rai_student_support

LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL_NAME=qwen2.5:latest
```

### 6. Set Up MySQL

Start MySQL and ensure it is running. The app will **auto-create** the database and table on first run. If needed, manually create the database:

```sql
CREATE DATABASE IF NOT EXISTS rai_student_support CHARACTER SET utf8mb4;
```

### 7. Set Up Local Qwen via Ollama

```powershell
# Start Ollama (runs in background after install)
ollama serve

# Pull the Qwen model (do this once — ~4 GB download)
ollama pull qwen2.5
```

> **Note:** The app works without Ollama — it falls back to a deterministic template explanation automatically.

### 8. Run the App

```powershell
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## Project Structure

```
RAI final/
├── app.py                      # Main Streamlit dashboard
├── config.py                   # Central config (features, LLM, MySQL, resources)
├── data_engine.py              # Synthetic student data generator
├── model_pipeline.py           # Logistic Regression training & calibration
├── shap_explainer.py           # SHAP LinearExplainer wrapper
├── uncertainty_engine.py       # Input validation & uncertainty deferral
├── llm_explainer.py            # Local Qwen explanation via Ollama
├── resource_lookup.py          # Approved voluntary support resource matching
├── safety_validator.py         # Safety & grounding validation
├── database.py                 # MySQL storage layer
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── artifacts/
│   ├── base_model.pkl          # Trained LogisticRegression
│   └── calibrated_model.pkl    # CalibratedClassifierCV
└── sample_survey_template.csv  # Survey template for upload
```

---

## Pipeline Flow

```
Student Survey (CSV/Excel Upload or Manual Form)
        ↓
Uncertainty Engine (Input Validation + Boundary Checks)
        ↓
Logistic Regression (Calibrated Probability Score)
        ↓
Uncertainty Detection (Flag borderline 0.45–0.55 for Human Review)
        ↓
SHAP LinearExplainer (Feature Attribution)
        ↓
Resource Lookup (Map SHAP signals → Approved Voluntary Resources)
        ↓
Local Qwen via Ollama (Grounded Narrative Explanation)
        ↓
Safety Validator (Block stigmatizing/punitive/hallucinated content)
        ↓
MySQL Storage (Survey + Prediction + SHAP + Resources + Advisor Decision)
        ↓
Streamlit Dashboard (Display + Advisor Review + History)
```

---

## Responsible AI Guardrails

- ✅ **Synthetic data only** — no real student records
- ✅ **Advisory only** — never for punishment or diagnosis
- ✅ **Voluntary resources** — all interventions require student + advisor consent
- ✅ **Non-causal SHAP** — attributions are correlations, not root causes
- ✅ **Uncertainty deferral** — borderline predictions flagged for human review
- ✅ **Safety validation** — blocks stigmatizing, punitive, or hallucinated LLM output
- ✅ **Environment variables** — MySQL credentials never hardcoded

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `MySQL offline` shown in sidebar | Start MySQL service; check `.env` credentials |
| `Local Qwen Offline` shown | Run `ollama serve` in a terminal; run `ollama pull qwen2.5` |
| `Missing required columns` on upload | Download the CSV template and check column names |
| App won't start | Activate venv: `venv\Scripts\activate`; reinstall: `pip install -r requirements.txt` |
| SHAP errors | Ensure `artifacts/base_model.pkl` exists (auto-generated on first run) |

---

## Model Details

- **Algorithm:** Scikit-learn `LogisticRegression` (lbfgs solver, C=1.0)
- **Calibration:** `CalibratedClassifierCV` (isotonic regression, 5-fold CV)
- **Features:** semester, attendance_rate, study_hours_per_week, assignment_completion_rate, midterm_score, lms_interactions_per_week, financial_stress_level, sleep_hours_per_night, campus_engagement_score, first_generation_student
- **Target:** `needs_support` (binary: 0/1)
- **Training data:** 2,000 synthetic records (seed=42)
- **Uncertainty band:** 0.45–0.55 (flagged for human review)

> **Important:** Performance metrics reflect synthetic data distributions only and must NOT be cited as real-world accuracy evidence.
