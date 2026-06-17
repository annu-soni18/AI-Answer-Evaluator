# database/db.py
import os
import sqlite3
from datetime import datetime

DB_PATH = "database/evaluations.db"


def get_connection():
    os.makedirs("database", exist_ok=True)
    return sqlite3.connect(DB_PATH)


def create_tables():
    conn   = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name   TEXT,
            student_name TEXT,
            total_marks  REAL,
            max_marks    REAL,
            percentage   REAL,
            pdf_path     TEXT,
            created_at   TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS question_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            evaluation_id   INTEGER,
            q_no            INTEGER,
            question        TEXT,
            ideal_answer    TEXT,
            student_answer  TEXT,
            max_marks       REAL,
            predicted_marks REAL,
            final_marks     REAL,
            feedback        TEXT,
            overridden      INTEGER DEFAULT 0,
            FOREIGN KEY (evaluation_id) REFERENCES evaluations(id)
        )
    """)

    conn.commit()
    conn.close()


def save_evaluation(class_name: str, student_name: str,
                    results: list, pdf_path: str) -> int:
    conn   = get_connection()
    cursor = conn.cursor()

    total_marks = sum(r["predicted_marks"] for r in results)
    max_marks   = sum(r["max_marks"] for r in results)
    percentage  = round((total_marks / max_marks) * 100, 1)

    cursor.execute("""
        INSERT INTO evaluations
        (class_name, student_name, total_marks, max_marks,
         percentage, pdf_path, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (class_name, student_name, total_marks, max_marks,
          percentage, pdf_path,
          datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

    evaluation_id = cursor.lastrowid

    for r in results:
        cursor.execute("""
            INSERT INTO question_results
            (evaluation_id, q_no, question, ideal_answer,
             student_answer, max_marks, predicted_marks,
             final_marks, feedback, overridden)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            evaluation_id,
            r["q_no"],
            r["question"],
            r.get("ideal_answer", ""),
            r.get("student_answer", ""),
            r["max_marks"],
            r["predicted_marks"],
            r["predicted_marks"],
            r.get("feedback", ""),
            0
        ))

    conn.commit()
    conn.close()
    return evaluation_id


def update_marks(evaluation_id: int, q_no: int,
                 new_marks: float):
    """Teacher overrides marks — updates DB permanently."""
    conn   = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE question_results
        SET final_marks = ?, overridden = 1
        WHERE evaluation_id = ? AND q_no = ?
    """, (new_marks, evaluation_id, q_no))

    # Recalculate total
    cursor.execute("""
        SELECT SUM(final_marks), SUM(max_marks)
        FROM question_results
        WHERE evaluation_id = ?
    """, (evaluation_id,))
    row        = cursor.fetchone()
    new_total  = round(row[0], 1)
    new_max    = row[1]
    new_pct    = round((new_total / new_max) * 100, 1)

    cursor.execute("""
        UPDATE evaluations
        SET total_marks = ?, percentage = ?
        WHERE id = ?
    """, (new_total, new_pct, evaluation_id))

    conn.commit()
    conn.close()
    return new_total, new_pct


def get_all_evaluations() -> list:
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, class_name, student_name, total_marks,
               max_marks, percentage, created_at
        FROM evaluations
        ORDER BY created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id":           r[0],
            "class_name":   r[1],
            "student_name": r[2],
            "total_marks":  r[3],
            "max_marks":    r[4],
            "percentage":   r[5],
            "created_at":   r[6]
        }
        for r in rows
    ]


def get_evaluation_details(evaluation_id: int) -> dict:
    conn   = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM evaluations WHERE id = ?
    """, (evaluation_id,))
    ev = cursor.fetchone()

    cursor.execute("""
        SELECT q_no, question, student_answer, max_marks,
               predicted_marks, final_marks, feedback, overridden
        FROM question_results
        WHERE evaluation_id = ?
        ORDER BY q_no
    """, (evaluation_id,))
    questions = cursor.fetchall()
    conn.close()

    return {
        "id":           ev[0],
        "class_name":   ev[1],
        "student_name": ev[2],
        "total_marks":  ev[3],
        "max_marks":    ev[4],
        "percentage":   ev[5],
        "pdf_path":     ev[6],
        "created_at":   ev[7],
        "questions": [
            {
                "q_no":            q[0],
                "question":        q[1],
                "student_answer":  q[2],
                "max_marks":       q[3],
                "predicted_marks": q[4],
                "final_marks":     q[5],
                "feedback":        q[6],
                "overridden":      q[7]
            }
            for q in questions
        ]
    }


def get_class_evaluations(class_name: str) -> list:
    """Get all student evaluations for a class."""
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, student_name, total_marks,
               max_marks, percentage, created_at
        FROM evaluations
        WHERE class_name = ?
        ORDER BY percentage DESC
    """, (class_name,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id":           r[0],
            "student_name": r[1],
            "total_marks":  r[2],
            "max_marks":    r[3],
            "percentage":   r[4],
            "created_at":   r[5]
        }
        for r in rows
    ]


if __name__ == "__main__":
    create_tables()
    print("Database ready")