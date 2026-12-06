"""
database.py — Stage 8: MySQL Storage for Student Surveys & Predictions

Stores survey inputs, calibrated predictions, uncertainty flags, SHAP attributions,
and advisor recommendations in MySQL.
All database credentials are read from environment variables.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

try:
    import pymysql
    _PYMYSQL_AVAILABLE = True
except ImportError:
    _PYMYSQL_AVAILABLE = False

try:
    import mysql.connector
    _MYSQL_CONNECTOR_AVAILABLE = True
except ImportError:
    _MYSQL_CONNECTOR_AVAILABLE = False

import config as cfg

logger = logging.getLogger(__name__)


def get_db_credentials() -> Dict[str, object]:
    """Retrieve MySQL credentials from environment variables or central config."""
    return {
        "host": os.environ.get("MYSQL_HOST", cfg.MYSQL_HOST),
        "port": int(os.environ.get("MYSQL_PORT", cfg.MYSQL_PORT)),
        "user": os.environ.get("MYSQL_USER", cfg.MYSQL_USER),
        "password": os.environ.get("MYSQL_PASSWORD", cfg.MYSQL_PASSWORD),
        "database": os.environ.get("MYSQL_DATABASE", cfg.MYSQL_DATABASE),
    }


def get_connection(use_database: bool = True, timeout: int = 3):
    """
    Establish a connection to MySQL using PyMySQL or mysql-connector.
    """
    creds = get_db_credentials()
    db_name = creds["database"] if use_database else None

    if _PYMYSQL_AVAILABLE:
        return pymysql.connect(
            host=creds["host"],
            port=creds["port"],
            user=creds["user"],
            password=creds["password"],
            database=db_name,
            connect_timeout=timeout,
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=True,
        )
    elif _MYSQL_CONNECTOR_AVAILABLE:
        conn_args = {
            "host": creds["host"],
            "port": creds["port"],
            "user": creds["user"],
            "password": creds["password"],
            "connection_timeout": timeout,
            "autocommit": True,
        }
        if db_name:
            conn_args["database"] = db_name
        return mysql.connector.connect(**conn_args)
    else:
        raise RuntimeError("Neither 'pymysql' nor 'mysql.connector' is available.")


def check_db_status() -> Dict[str, object]:
    """
    Verify MySQL connectivity and fetch row count.
    """
    creds = get_db_credentials()
    status = {
        "connected": False,
        "host": creds["host"],
        "port": creds["port"],
        "database": creds["database"],
        "table": cfg.MYSQL_TABLE,
        "total_records": 0,
        "error": None,
    }

    try:
        conn = get_connection(use_database=True, timeout=2)
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) AS total FROM {cfg.MYSQL_TABLE}")
        row = cursor.fetchone()
        if isinstance(row, dict):
            status["total_records"] = row.get("total", 0)
        elif isinstance(row, (tuple, list)):
            status["total_records"] = row[0]
        cursor.close()
        conn.close()
        status["connected"] = True
    except Exception as exc:
        status["error"] = str(exc)
        logger.warning("MySQL status check failed: %s", exc)

    return status


def init_db() -> Tuple[bool, Optional[str]]:
    """
    Ensure the MySQL database and table exist with the 10-feature schema.
    """
    creds = get_db_credentials()
    db_name = creds["database"]
    table_name = cfg.MYSQL_TABLE

    try:
        # Step 1: Connect without database and create database if missing
        conn = get_connection(use_database=False, timeout=3)
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4;")
        cursor.close()
        conn.close()

        # Step 2: Connect to the database and create table
        conn = get_connection(use_database=True, timeout=3)
        cursor = conn.cursor()
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS `{table_name}` (
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id VARCHAR(100) NOT NULL,
            semester INT NOT NULL,
            attendance_rate FLOAT NOT NULL,
            study_hours_per_week FLOAT NOT NULL,
            assignment_completion_rate FLOAT NOT NULL,
            midterm_score FLOAT NOT NULL,
            lms_interactions_per_week INT NOT NULL,
            financial_stress_level INT NOT NULL,
            sleep_hours_per_night FLOAT NOT NULL,
            campus_engagement_score INT NOT NULL,
            first_generation_student INT NOT NULL,
            priority_score FLOAT NULL,
            status VARCHAR(100) NOT NULL,
            is_deferred BOOLEAN NOT NULL DEFAULT FALSE,
            deferral_reason TEXT NULL,
            shap_attributions TEXT NULL,
            recommended_resources TEXT NULL,
            llm_priority_tier VARCHAR(100) NULL,
            llm_action VARCHAR(255) NULL,
            advisor_review VARCHAR(100) DEFAULT '⏳ Pending',
            advisor_notes TEXT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        cursor.execute(create_table_sql)

        # Alter table if existing schema has old columns
        cursor.execute(f"DESCRIBE `{table_name}`")
        existing_cols = [r["Field"] if isinstance(r, dict) else r[0] for r in cursor.fetchall()]
        new_cols_defs = [
            ("semester", "INT NOT NULL DEFAULT 1"),
            ("attendance_rate", "FLOAT NOT NULL DEFAULT 80.0"),
            ("study_hours_per_week", "FLOAT NOT NULL DEFAULT 15.0"),
            ("assignment_completion_rate", "FLOAT NOT NULL DEFAULT 75.0"),
            ("midterm_score", "FLOAT NOT NULL DEFAULT 70.0"),
            ("lms_interactions_per_week", "INT NOT NULL DEFAULT 15"),
            ("financial_stress_level", "INT NOT NULL DEFAULT 2"),
            ("sleep_hours_per_night", "FLOAT NOT NULL DEFAULT 7.0"),
            ("campus_engagement_score", "INT NOT NULL DEFAULT 5"),
            ("first_generation_student", "INT NOT NULL DEFAULT 0"),
        ]
        for col_name, col_type in new_cols_defs:
            if col_name not in existing_cols:
                try:
                    cursor.execute(f"ALTER TABLE `{table_name}` ADD COLUMN `{col_name}` {col_type};")
                except Exception:
                    pass

        # Ensure any legacy columns do not block new inserts
        legacy_cols = ["workload_hours", "course_difficulty", "resource_access", "prior_cgpa"]
        for old_c in legacy_cols:
            if old_c in existing_cols:
                try:
                    cursor.execute(f"ALTER TABLE `{table_name}` MODIFY COLUMN `{old_c}` FLOAT NULL DEFAULT NULL;")
                except Exception:
                    pass

        cursor.close()
        conn.close()
        logger.info("MySQL database '%s' and table '%s' ready.", db_name, table_name)
        return True, None
    except Exception as exc:
        err_msg = f"Failed to initialize MySQL database: {exc}"
        logger.error(err_msg)
        return False, err_msg


def save_evaluation(record: Dict[str, object]) -> Tuple[bool, Optional[str]]:
    """
    Save or update a single student evaluation record in MySQL.
    """
    table_name = cfg.MYSQL_TABLE

    try:
        init_db()
        conn = get_connection(use_database=True, timeout=3)
        cursor = conn.cursor()

        shap_val = record.get("shap_attributions")
        if isinstance(shap_val, (dict, list)):
            shap_val = json.dumps(shap_val)

        rec_res = record.get("recommended_resources")
        if isinstance(rec_res, list):
            rec_res = "; ".join(
                r.get("resource_name", str(r)) if isinstance(r, dict) else str(r)
                for r in rec_res
            )

        sql = f"""
        INSERT INTO `{table_name}` (
            student_id, semester, attendance_rate, study_hours_per_week,
            assignment_completion_rate, midterm_score, lms_interactions_per_week,
            financial_stress_level, sleep_hours_per_night, campus_engagement_score,
            first_generation_student, priority_score, status, is_deferred,
            deferral_reason, shap_attributions, recommended_resources,
            llm_priority_tier, llm_action, advisor_review, advisor_notes
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """
        params = (
            str(record.get("student_id", "Unknown")),
            int(record.get("semester", 1)),
            float(record.get("attendance_rate", 80.0)),
            float(record.get("study_hours_per_week", 15.0)),
            float(record.get("assignment_completion_rate", 75.0)),
            float(record.get("midterm_score", 70.0)),
            int(record.get("lms_interactions_per_week", 15)),
            int(record.get("financial_stress_level", 2)),
            float(record.get("sleep_hours_per_night", 7.0)),
            int(record.get("campus_engagement_score", 5)),
            int(record.get("first_generation_student", 0)),
            float(record.get("priority_score")) if record.get("priority_score") is not None else None,
            str(record.get("status", "Unknown")),
            bool(record.get("is_deferred", False)),
            str(record.get("deferral_reason") or record.get("issues") or ""),
            shap_val,
            rec_res,
            record.get("llm_priority_tier"),
            record.get("llm_action"),
            record.get("advisor_review", "⏳ Pending"),
            record.get("advisor_notes", ""),
        )
        cursor.execute(sql, params)
        cursor.close()
        conn.close()
        return True, None
    except Exception as exc:
        err_msg = f"Failed to save record to MySQL: {exc}"
        logger.error(err_msg)
        return False, err_msg


def save_batch_evaluations(records: List[Dict[str, object]]) -> Tuple[int, Optional[str]]:
    """
    Save multiple student evaluations to MySQL.
    """
    if not records:
        return 0, None

    try:
        init_db()
        conn = get_connection(use_database=True, timeout=5)
        cursor = conn.cursor()
        table_name = cfg.MYSQL_TABLE

        sql = f"""
        INSERT INTO `{table_name}` (
            student_id, semester, attendance_rate, study_hours_per_week,
            assignment_completion_rate, midterm_score, lms_interactions_per_week,
            financial_stress_level, sleep_hours_per_night, campus_engagement_score,
            first_generation_student, priority_score, status, is_deferred,
            deferral_reason, shap_attributions, recommended_resources,
            llm_priority_tier, llm_action, advisor_review, advisor_notes
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """

        param_list = []
        for r in records:
            shap_val = r.get("shap_attributions")
            if isinstance(shap_val, (dict, list)):
                shap_val = json.dumps(shap_val)

            rec_res = r.get("recommended_resources")
            if isinstance(rec_res, list):
                rec_res = "; ".join(
                    item.get("resource_name", str(item)) if isinstance(item, dict) else str(item)
                    for item in rec_res
                )

            param_list.append((
                str(r.get("student_id", "Unknown")),
                int(r.get("semester", 1)),
                float(r.get("attendance_rate", 80.0)),
                float(r.get("study_hours_per_week", 15.0)),
                float(r.get("assignment_completion_rate", 75.0)),
                float(r.get("midterm_score", 70.0)),
                int(r.get("lms_interactions_per_week", 15)),
                int(r.get("financial_stress_level", 2)),
                float(r.get("sleep_hours_per_night", 7.0)),
                int(r.get("campus_engagement_score", 5)),
                int(r.get("first_generation_student", 0)),
                float(r.get("priority_score")) if r.get("priority_score") is not None else None,
                str(r.get("status", "Unknown")),
                bool(r.get("is_deferred", False)),
                str(r.get("deferral_reason") or r.get("issues") or ""),
                shap_val,
                rec_res,
                r.get("llm_priority_tier"),
                r.get("llm_action"),
                r.get("advisor_review", "⏳ Pending"),
                r.get("advisor_notes", ""),
            ))

        cursor.executemany(sql, param_list)
        inserted_count = cursor.rowcount
        cursor.close()
        conn.close()
        return inserted_count, None
    except Exception as exc:
        err_msg = f"Failed batch save to MySQL: {exc}"
        logger.error(err_msg)
        return 0, err_msg


def get_saved_history(limit: int = 200) -> pd.DataFrame:
    """
    Fetch historical saved survey evaluations and predictions from MySQL.
    """
    table_name = cfg.MYSQL_TABLE
    try:
        conn = get_connection(use_database=True, timeout=3)
        sql = f"""
        SELECT 
            id, student_id, semester, attendance_rate, study_hours_per_week,
            assignment_completion_rate, midterm_score, lms_interactions_per_week,
            financial_stress_level, sleep_hours_per_night, campus_engagement_score,
            first_generation_student, priority_score, status,
            is_deferred, deferral_reason, recommended_resources,
            llm_priority_tier, llm_action, advisor_review, advisor_notes,
            created_at
        FROM `{table_name}`
        ORDER BY id DESC
        LIMIT %s
        """
        if _PYMYSQL_AVAILABLE:
            with conn.cursor() as cursor:
                cursor.execute(sql, (limit,))
                rows = cursor.fetchall()
            df = pd.DataFrame(rows)
        else:
            df = pd.read_sql(sql, conn, params=[limit])

        conn.close()
        return df
    except Exception as exc:
        logger.warning("Could not fetch history from MySQL (%s). Returning empty table.", exc)
        return pd.DataFrame()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Checking MySQL connection status...")
    st = check_db_status()
    print("Status:", st)
