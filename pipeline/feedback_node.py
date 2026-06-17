# pipeline/feedback_node.py
# Generates human-readable feedback for each answer via Groq

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()


def generate_feedback(question: str, ideal_answer: str,
                       student_answer: str, predicted_marks: float,
                       max_marks: int) -> str:
    """
    Generates written feedback explaining the score.

    Args:
        question:        Exam question
        ideal_answer:    LLM ideal answer
        student_answer:  Student's answer
        predicted_marks: Marks awarded by ML model
        max_marks:       Maximum marks

    Returns:
        Feedback string (2-3 sentences)
    """
    api_key    = os.getenv("GROQ_API_KEY")
    percentage = round((predicted_marks / max_marks) * 100)

    prompt = f"""You are a teacher giving feedback on a student's exam answer.

Question: {question}

Ideal Answer: {ideal_answer}

Student's Answer: {student_answer}

Marks Awarded: {predicted_marks} out of {max_marks} ({percentage}%)

Write 2-3 sentences of constructive feedback:
- Start with what the student did well (if anything)
- Mention what key points were missing or incorrect
- Keep it encouraging and specific
- Do NOT repeat the marks in the feedback

Write feedback now:"""

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.5,
            "max_tokens": 200
        }
    )
    return response.json()["choices"][0]["message"]["content"].strip()


def generate_all_feedback(scored_qa: list) -> list:
    """
    Generates feedback for all scored answers.

    Args:
        scored_qa: List with question, ideal_answer,
                   student_answer, predicted_marks, max_marks

    Returns:
        Same list with feedback added
    """
    print(f"[FEEDBACK] Generating feedback for {len(scored_qa)} answers ...")

    with_feedback = []
    for qa in scored_qa:
        print(f"  Q{qa['q_no']} ...", end=" ", flush=True)

        feedback = generate_feedback(
            question        = qa["question"],
            ideal_answer    = qa["ideal_answer"],
            student_answer  = qa["student_answer"],
            predicted_marks = qa["predicted_marks"],
            max_marks       = qa["max_marks"]
        )
        with_feedback.append({**qa, "feedback": feedback})
        print("done")
        time.sleep(0.5)

    print("[FEEDBACK] All feedback generated ✅")
    return with_feedback


# ── Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    feedback = generate_feedback(
        question        = "Explain photosynthesis.",
        ideal_answer    = "Photosynthesis converts sunlight, CO2 and water into glucose using chlorophyll in chloroplasts.",
        student_answer  = "Plants make food using sunlight and water.",
        predicted_marks = 2.5,
        max_marks       = 5
    )
    print(feedback)