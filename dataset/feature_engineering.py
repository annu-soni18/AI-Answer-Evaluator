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