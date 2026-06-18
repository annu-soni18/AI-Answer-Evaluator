# dataset/feature_engineering.py
# Reads enriched CSV → extracts 11 features → saves features.csv
from utils.helpers import extract_features, extract_keywords, tfidf_sim, FEATURE_NAMES
import os
import sys
import re
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


# ── Config ────────────────────────────────────────────────────────────
PROCESSED_CSV = "data/processed/answer_eval_dataset.csv"
FEATURES_CSV  = "data/processed/features.csv"

# Note: length features excluded — caused scoring bias in training
# FEATURE_NAMES = [
#     "student_ideal_sim",
#     "student_question_sim",
#     "ideal_question_sim",
#     "combined_alignment",
#     "ideal_kw_coverage",
#     "question_kw_coverage",
#     "keywords_missed",
#     "bigram_student_ideal",
#     "bigram_student_question",
#     "unique_words_ratio",
#     "originality_score"
# ]


# def extract_keywords(text: str) -> set:
#     stopwords = {
#         "that","this","with","from","they","have","been","were",
#         "will","their","about","which","when","also","more","some",
#         "such","than","then","them","these","into","your","what"
#     }
#     words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
#     return set(w for w in words if w not in stopwords)


# def tfidf_sim(text1: str, text2: str, ngram: tuple = (1, 1)) -> float:
#     try:
#         vec    = TfidfVectorizer(ngram_range=ngram)
#         matrix = vec.fit_transform([text1, text2])
#         return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
#     except Exception:
#         return 0.0


# def extract_features(question: str, ideal_answer: str, student_answer: str) -> list:
#     q, i, s = question, ideal_answer, student_answer

#     # Unigram TF-IDF
#     f1 = tfidf_sim(s, i, (1, 1))
#     f2 = tfidf_sim(s, q, (1, 1))
#     f3 = tfidf_sim(i, q, (1, 1))
#     f4 = (f1 + f2) / 2

#     # Keyword coverage
#     i_kw = extract_keywords(i)
#     s_kw = extract_keywords(s)
#     q_kw = extract_keywords(q)
#     f5  = len(s_kw & i_kw) / max(len(i_kw), 1)
#     f6  = len(s_kw & q_kw) / max(len(q_kw), 1)
#     f7  = len(i_kw - s_kw)  / max(len(i_kw), 1)

#     # Bigram TF-IDF
#     f8  = tfidf_sim(s, i, (2, 2))
#     f9  = tfidf_sim(s, q, (2, 2))

#     # Vocabulary
#     s_words = s.lower().split()
#     f10 = len(set(s_words)) / max(len(s_words), 1)
#     f11 = len(s_kw - i_kw - q_kw) / max(len(s_kw), 1)

#     return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11]


def run_feature_engineering():
    print("=" * 55)
    print("  Answer Evaluator — Feature Engineering")
    print("=" * 55)

    if not os.path.exists(PROCESSED_CSV):
        print(f"\n[ERROR] {PROCESSED_CSV} not found.")
        print("Run build_dataset.py first.")
        sys.exit(1)

    print(f"\n[1/3] Loading dataset ...")
    df    = pd.read_csv(PROCESSED_CSV)
    total = len(df)
    print(f"      {total:,} rows loaded")

    print(f"\n[2/3] Extracting {len(FEATURE_NAMES)} features per row ...")
    all_features = []

    for idx, row in df.iterrows():
        feats = extract_features(
            question       = str(row["question"]),
            ideal_answer   = str(row["ideal_answer"]),
            student_answer = str(row["student_answer"])
        )
        all_features.append(feats)
        done = len(all_features)
        if done % 200 == 0 or done == total:
            print(f"      {done}/{total} rows processed ...")

    X = np.array(all_features)
    y = df["normalized_score"].values

    print(f"\n[3/3] Saving to {FEATURES_CSV} ...")
    os.makedirs("data/processed", exist_ok=True)
    feature_df = pd.DataFrame(X, columns=FEATURE_NAMES)
    feature_df["normalized_score"] = y
    feature_df["essay_set"]        = df["essay_set"].values
    feature_df["marks_awarded"]    = df["marks_awarded"].values
    feature_df["max_marks"]        = df["max_marks"].values
    feature_df.to_csv(FEATURES_CSV, index=False)

    print("\n" + "=" * 55)
    print(f"  Saved  → {FEATURES_CSV}")
    print(f"  Shape  : {feature_df.shape}")
    print("=" * 55)
    return feature_df


if __name__ == "__main__":
    run_feature_engineering()