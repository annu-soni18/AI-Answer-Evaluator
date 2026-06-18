# pipeline/ideal_ans_node.py
# Generates ideal answer for each question via Groq
from utils.helpers import get_word_limit
import os
import time
import requests
from dotenv import load_dotenv


load_dotenv()


# def get_word_limit(max_marks: int) -> str:
#     """Word limit based on marks — so ideal answer matches expected length."""
#     if max_marks <= 3:    return "50-80 words"
#     elif max_marks <= 6:  return "100-150 words"
#     elif max_marks <= 10: return "150-200 words"
#     elif max_marks <= 15: return "200-250 words"
#     elif max_marks <= 30: return "300-400 words"
#     else:                 return "400-500 words"


def generate_ideal_answer(question: str, max_marks: int) -> str:
    """
    Calls Groq LLaMA to generate ideal answer for a question.

    Args:
        question:  The exam question text
        max_marks: Maximum marks for this question

    Returns:
        Ideal answer string
    """
    api_key    = os.getenv("GROQ_API_KEY")
    word_limit = get_word_limit(max_marks)

    prompt = f"""You are a knowledgeable student writing an exam answer.

This question is worth {max_marks} marks.
Write a strong answer in {word_limit} only.
Write clearly and to the point.
Cover all key concepts needed for full marks.
Do NOT add unnecessary padding or filler sentences.

Question: {question}

Write the ideal answer now ({word_limit} maximum):"""

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 600
        }
    )
    return response.json()["choices"][0]["message"]["content"].strip()


def generate_all_ideal_answers(qa_pairs: list) -> list:
    """
    Generates ideal answers for all questions.

    Args:
        qa_pairs: List of {q_no, question, max_marks, student_answer}

    Returns:
        Same list with ideal_answer added to each dict
    """
    print(f"[IDEAL ANS] Generating ideal answers for {len(qa_pairs)} questions ...")

    enriched = []
    for i, qa in enumerate(qa_pairs):
        print(f"  Q{qa['q_no']} ...", end=" ", flush=True)

        ideal = generate_ideal_answer(qa["question"], qa["max_marks"])
        enriched.append({**qa, "ideal_answer": ideal})

        print(f"done ({len(ideal.split())} words)")
        time.sleep(0.5)  # avoid rate limit

    print(f"[IDEAL ANS] All ideal answers generated ✅")
    return enriched


# ── Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_qa = [
        {"q_no": 1, "question": "Explain photosynthesis.", "max_marks": 5, "student_answer": ""},
        {"q_no": 2, "question": "What is Newton's second law?", "max_marks": 3, "student_answer": ""}
    ]
    result = generate_all_ideal_answers(test_qa)
    for r in result:
        print(f"\nQ{r['q_no']}: {r['ideal_answer'][:100]}...")