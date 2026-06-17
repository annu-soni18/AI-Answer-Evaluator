# dataset/build_dataset.py
# Reads ASAP TSV → enriches with question + ideal answer → saves CSV

import os
import sys
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────
RAW_DATA_PATH     = "data/raw/training_set_rel3.tsv"
OUTPUT_CSV_PATH   = "data/processed/answer_eval_dataset.csv"
SAMPLE_PER_PROMPT = 200

MAX_MARKS = {1: 12, 2: 6, 3: 3, 4: 3, 5: 4, 6: 4, 7: 30, 8: 60}
GRADE     = {1: 8, 2: 10, 3: 10, 4: 10, 5: 8, 6: 10, 7: 7, 8: 10}

QUESTIONS = {
    1: "Many people use computers in their daily lives. Some people believe computers have a positive effect on society because they help with learning, communication, and exploring the world. Others disagree and feel people spend too much time on computers and less time exercising, enjoying nature, and interacting with family and friends. Write a persuasive essay arguing whether computers have a positive or negative effect on people.",
    2: "Some people think that the spirit or drive of competition is a positive thing. Others believe that competition can have negative effects on people. Write a persuasive essay arguing whether competition is positive or negative. Use specific reasons and examples to support your argument.",
    3: "Read the excerpt from the memoir about the Empire State Building. Write a response essay that demonstrates your understanding of the passage and explain what you learned from reading it.",
    4: "Read the excerpt about the winter Olympian who overcame adversity. Write a response essay explaining what you learned from this passage and how the author supports the central message.",
    5: "Read the excerpt from Narciso Rodriguez about his experience as a fashion designer influenced by his Cuban heritage. Write a response essay explaining what you learned about the author and how his background influences his work.",
    6: "Read the excerpt about the Saigon Zoo and Botanical Gardens. Write a response essay explaining what you learned from the passage and how effectively it communicates its significance.",
    7: "Write a story about a time when you or someone you know showed patience. Include specific details about what happened, how the person felt, and what the outcome was.",
    8: "Tell a true story in which laughter was one element or an important part. Use descriptive details and vivid language to bring the experience to life."
}


def get_word_limit(max_marks: int) -> str:
    if max_marks <= 3:    return "50-80 words"
    elif max_marks <= 6:  return "100-150 words"
    elif max_marks <= 12: return "200-250 words"
    elif max_marks <= 30: return "300-400 words"
    else:                 return "400-500 words"


def generate_ideal_answer(api_key: str, set_id: int) -> str:
    question   = QUESTIONS[set_id]
    max_marks  = MAX_MARKS[set_id]
    grade      = GRADE[set_id]
    word_limit = get_word_limit(max_marks)

    prompt = f"""You are a Grade {grade} student who is very good at writing.
This question is worth {max_marks} marks.
Write a strong answer in {word_limit} only.
Write naturally like a student — clear, confident, to the point.
Do NOT write like a professor or textbook.
Cover all key points needed for full marks.

Question: {question}

Remember: {word_limit} maximum. Student style only."""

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


def build_dataset():
    print("=" * 55)
    print("  Answer Evaluator — Dataset Builder")
    print("=" * 55)

    if not os.path.exists(RAW_DATA_PATH):
        print(f"\n[ERROR] File not found: {RAW_DATA_PATH}")
        print("Place training_set_rel3.tsv in data/raw/")
        sys.exit(1)

    print(f"\n[1/4] Loading ASAP dataset ...")
    df = pd.read_csv(RAW_DATA_PATH, sep='\t', encoding='ISO-8859-1')
    print(f"      {len(df):,} rows loaded")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("[ERROR] GROQ_API_KEY not found in .env")
        sys.exit(1)

    print("\n[2/4] Generating ideal answers (8 API calls) ...")
    ideal_cache = {}
    for set_id in range(1, 9):
        print(f"      Prompt {set_id}/8 ...", end=" ", flush=True)
        ideal_cache[set_id] = generate_ideal_answer(api_key, set_id)
        print(f"done ({len(ideal_cache[set_id].split())} words)")
        time.sleep(1)

    print(f"\n[3/4] Building dataset ({SAMPLE_PER_PROMPT} rows per prompt) ...")
    rows = []
    for set_id in range(1, 9):
        subset = df[df['essay_set'] == set_id].dropna(
            subset=['essay', 'domain1_score']
        ).head(SAMPLE_PER_PROMPT)

        for _, row in subset.iterrows():
            marks = float(row['domain1_score'])
            rows.append({
                "essay_id":         int(row['essay_id']),
                "essay_set":        set_id,
                "question":         QUESTIONS[set_id],
                "ideal_answer":     ideal_cache[set_id],
                "student_answer":   str(row['essay']).strip(),
                "max_marks":        MAX_MARKS[set_id],
                "marks_awarded":    marks,
                "normalized_score": round(marks / MAX_MARKS[set_id], 4)
            })
        print(f"      Set {set_id}: {len(subset)} rows added")

    print(f"\n[4/4] Saving to {OUTPUT_CSV_PATH} ...")
    os.makedirs("data/processed", exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(OUTPUT_CSV_PATH, index=False)

    print("\n" + "=" * 55)
    print(f"  Saved → {OUTPUT_CSV_PATH}")
    print(f"  Total rows : {len(result_df):,}")
    print("=" * 55)
    return result_df


if __name__ == "__main__":
    build_dataset()