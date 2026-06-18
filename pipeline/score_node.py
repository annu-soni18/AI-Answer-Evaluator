# pipeline/score_node.py
# Hybrid scoring — LLM primary + ML confidence checker
from utils.helpers import extract_features, extract_keywords, tfidf_sim, FEATURE_NAMES
import os
import re
import time
import json
import joblib
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv


load_dotenv()

MODEL_PATH = "data/models/scorer_model.pkl"



# ── ML Model scorer ───────────────────────────────────────────────────
def ml_score(question: str, ideal: str,
             student: str, max_marks: int) -> float:
    """Returns predicted marks using trained ML model."""
    try:
        model    = joblib.load(MODEL_PATH)
        features = np.array(
            extract_features(question, ideal, student)
        ).reshape(1, -1)
        norm_score = float(model.predict(features)[0])
        norm_score = max(0.0, min(1.0, norm_score))
        return round(norm_score * max_marks, 1)
    except Exception as e:
        print(f"[ML] Error: {e}")
        return None


# ── LLM scorer ────────────────────────────────────────────────────────
def llm_score(question: str, ideal: str,
              student: str, max_marks: int) -> dict:
    """Returns predicted marks using Groq LLM."""
    api_key = os.getenv("GROQ_API_KEY")

    prompt = f"""You are a strict but fair examiner.

Question: {question}
Maximum Marks: {max_marks}

Ideal Answer:
{ideal}

Student Answer:
{student}

Evaluate and assign marks out of {max_marks}.
Consider: key concepts covered, factual accuracy,
relevance to question. Give partial credit fairly.
Don't penalize for bullet points vs paragraphs.

Respond ONLY in this exact JSON:
{{
  "marks_awarded": <number 0 to {max_marks}>,
  "reason": "<one line reason>"
}}"""

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 150
        }
    )

    content = response.json()["choices"][0]["message"]["content"]
    start   = content.find("{")
    end     = content.rfind("}") + 1
    result  = json.loads(content[start:end])
    marks   = float(result["marks_awarded"])
    marks   = max(0, min(float(max_marks), marks))
    return {
        "marks":  round(marks, 1),
        "reason": result.get("reason", "")
    }


# ── Hybrid scorer ─────────────────────────────────────────────────────
def hybrid_score(question: str, ideal: str,
                 student: str, max_marks: int) -> dict:
    """
    Combines LLM + ML scores.
    LLM is primary scorer.
    ML acts as confidence checker.
    Large difference → flags for manual review.
    """
    # LLM score (primary)
    llm_result  = llm_score(question, ideal, student, max_marks)
    llm_marks   = llm_result["marks"]

    # ML score (confidence checker)
    ml_marks    = ml_score(question, ideal, student, max_marks)

    # Confidence check
    if ml_marks is not None:
        difference  = abs(llm_marks - ml_marks) / max(max_marks, 1)
        confident   = difference <= 0.30
        confidence  = "✅ High" if confident else "⚠️ Low"
        review_flag = not confident
    else:
        confidence  = "✅ High"
        review_flag = False
        ml_marks    = None

    return {
        "predicted_marks":  llm_marks,
        "ml_marks":         ml_marks,
        "normalized_score": round(llm_marks / max_marks, 4),
        "confidence":       confidence,
        "needs_review":     review_flag,
        "reason":           llm_result["reason"]
    }


# ── Score all answers ─────────────────────────────────────────────────
def score_all_answers(enriched_qa: list) -> list:
    """Scores all QA pairs using hybrid approach."""
    print(f"[SCORE] Scoring {len(enriched_qa)} answers (LLM + ML hybrid)...")

    scored = []
    for qa in enriched_qa:
        print(f"  Q{qa['q_no']} ...", end=" ", flush=True)

        result = hybrid_score(
            question  = qa["question"],
            ideal     = qa["ideal_answer"],
            student   = qa["student_answer"],
            max_marks = qa["max_marks"]
        )

        scored.append({
            **qa,
            "predicted_marks":  result["predicted_marks"],
            "ml_marks":         result["ml_marks"],
            "normalized_score": result["normalized_score"],
            "confidence":       result["confidence"],
            "needs_review":     result["needs_review"],
        })

        flag = "⚠️ review" if result["needs_review"] else "✅"
        print(
            f"LLM:{result['predicted_marks']}/{qa['max_marks']} "
            f"ML:{result['ml_marks']} {flag}"
        )
        time.sleep(0.3)

    total = sum(q["predicted_marks"] for q in scored)
    max_t = sum(q["max_marks"] for q in scored)
    print(f"[SCORE] Total: {total}/{max_t}")
    return scored