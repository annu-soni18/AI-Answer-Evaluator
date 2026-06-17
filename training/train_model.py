# training/train_model.py
# Loads features.csv → trains RF model → saves scorer_model.pkl

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ── Config ────────────────────────────────────────────────────────────
FEATURES_CSV = "data/processed/features.csv"
MODEL_PATH   = "data/models/scorer_model.pkl"

FEATURE_NAMES = [
    "student_ideal_sim",
    "student_question_sim",
    "ideal_question_sim",
    "combined_alignment",
    "ideal_kw_coverage",
    "question_kw_coverage",
    "keywords_missed",
    "bigram_student_ideal",
    "bigram_student_question",
    "unique_words_ratio",
    "originality_score"
]


def train():
    print("=" * 55)
    print("  Answer Evaluator — Model Training")
    print("=" * 55)

    if not os.path.exists(FEATURES_CSV):
        print(f"[ERROR] {FEATURES_CSV} not found.")
        print("Run feature_engineering.py first.")
        sys.exit(1)

    print(f"\n[1/4] Loading features ...")
    df = pd.read_csv(FEATURES_CSV)
    X  = df[FEATURE_NAMES].values
    y  = df["normalized_score"].values
    print(f"      X shape : {X.shape}")
    print(f"      y mean  : {y.mean():.3f}")

    print(f"\n[2/4] Splitting (80/20) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"      Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

    print(f"\n[3/4] Training Random Forest ...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    r2    = r2_score(y_test, preds)

    print(f"\n[4/4] Results:")
    print(f"      RMSE : {rmse:.4f}")
    print(f"      R2   : {r2:.4f}")

    importances = model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]
    print(f"\n  Feature Importance:")
    for rank, idx in enumerate(sorted_idx):
        bar = "█" * int(importances[idx] * 100)
        print(f"    {rank+1:2d}. {FEATURE_NAMES[idx]:<25s} {importances[idx]:.4f}  {bar}")

    os.makedirs("data/models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\n" + "=" * 55)
    print(f"  Model saved → {MODEL_PATH}")
    print(f"  RMSE: {rmse:.4f}  |  R2: {r2:.4f}")
    print("=" * 55)
    return model


if __name__ == "__main__":
    train()