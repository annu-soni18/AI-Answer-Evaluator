# utils/helpers.py
# Shared utility functions used across the pipeline
# Following DRY principle — one place, used everywhere

import re
import base64
import os
from PIL import Image
import io
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Image encoding ────────────────────────────────────────────────────
def encode_image(image_path: str) -> tuple:
    """
    Convert any image or PDF to JPEG base64.
    Supports: jpg, jpeg, png, webp, pdf

    Returns:
        (base64_string, mime_type)
    """
    ext = image_path.lower().split(".")[-1]

    if ext == "pdf":
        try:
            import fitz
            doc      = fitz.open(image_path)
            page     = doc[0]
            pix      = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("jpeg")
            doc.close()
        except ImportError:
            raise Exception("PDF support needs PyMuPDF. Run: pip install pymupdf")
    else:
        with Image.open(image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=95)
            img_bytes = buffer.getvalue()

    b64 = base64.b64encode(img_bytes).decode("utf-8")
    return b64, "image/jpeg"


# ── Text processing ───────────────────────────────────────────────────
def extract_keywords(text: str) -> set:
    """
    Extract meaningful keywords from text.
    Filters out short words and common stopwords.

    Returns:
        Set of keyword strings
    """
    stopwords = {
        "that", "this", "with", "from", "they", "have", "been",
        "were", "will", "their", "about", "which", "when", "also",
        "more", "some", "such", "than", "then", "them", "these",
        "into", "your", "what", "just", "like", "very", "only",
        "over", "even", "back", "most", "make", "know", "take"
    }
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    return set(w for w in words if w not in stopwords)


def tfidf_sim(text1: str, text2: str, ngram: tuple = (1, 1)) -> float:
    """
    TF-IDF cosine similarity between two texts.

    Args:
        text1, text2: Input texts
        ngram: (1,1) for unigrams, (2,2) for bigrams

    Returns:
        Float between 0 and 1
    """
    try:
        vec    = TfidfVectorizer(ngram_range=ngram)
        matrix = vec.fit_transform([text1, text2])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except Exception:
        return 0.0


# ── Scoring helpers ───────────────────────────────────────────────────
def normalize_score(marks: float, max_marks: int) -> float:
    """
    Convert raw marks to 0-1 scale.

    Example:
        normalize_score(8, 12) → 0.6667
        normalize_score(3, 60) → 0.05
    """
    return round(marks / max_marks, 4)


def denormalize_score(normalized: float, max_marks: int) -> float:
    """
    Convert 0-1 score back to actual marks.

    Example:
        denormalize_score(0.6667, 5) → 3.33
    """
    return round(normalized * max_marks, 2)


def grade(pct: float) -> str:
    """
    Convert percentage to letter grade.

    Example:
        grade(76) → "A"
        grade(55) → "C"
    """
    if pct >= 75: return "A"
    if pct >= 60: return "B"
    if pct >= 45: return "C"
    if pct >= 35: return "D"
    return "F"


def score_color(pct: float) -> str:
    """
    Returns color string based on score percentage.
    Used in Streamlit UI for visual feedback.

    Returns:
        Green for good, yellow for average, red for poor
    """
    if pct >= 60: return "#4ade80"
    if pct >= 40: return "#facc15"
    return "#f87171"


# ── File helpers ──────────────────────────────────────────────────────
def name_from_file(filename: str) -> str:
    """
    Extract student name from uploaded filename.

    Example:
        name_from_file("Annu_Soni.jpg") → "Annu Soni"
        name_from_file("john-doe.pdf")  → "John Doe"
    """
    n = filename.rsplit(".", 1)[0]
    return n.replace("_", " ").replace("-", " ").strip().title()


def save_temp(uploaded_file) -> str:
    """
    Save a Streamlit uploaded file to a temp location.
    Returns the temp file path.
    """
    import tempfile
    ext = "." + uploaded_file.name.split(".")[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as t:
        t.write(uploaded_file.read())
        return t.name


def get_word_limit(max_marks: int) -> str:
    """
    Returns appropriate word limit for ideal answer
    generation based on question marks.

    Example:
        get_word_limit(3)  → "50-80 words"
        get_word_limit(12) → "200-250 words"
    """
    if max_marks <= 3:    return "50-80 words"
    elif max_marks <= 6:  return "100-150 words"
    elif max_marks <= 12: return "200-250 words"
    elif max_marks <= 30: return "300-400 words"
    else:                 return "400-500 words"


# ── Feature extraction ────────────────────────────────────────────────
def extract_features(question: str,
                     ideal_answer: str,
                     student_answer: str) -> list:
    """
    Extracts 11 numeric features from question + ideal + student triplet.
    Used by both feature_engineering.py (training) and score_node.py (prediction).
    Keeping it here ensures training and prediction use identical feature logic.

    Features:
        f1  - TF-IDF unigram: student vs ideal
        f2  - TF-IDF unigram: student vs question
        f3  - TF-IDF unigram: ideal vs question
        f4  - Combined alignment (avg of f1, f2)
        f5  - Ideal keyword coverage
        f6  - Question keyword coverage
        f7  - Keywords missed ratio
        f8  - TF-IDF bigram: student vs ideal
        f9  - TF-IDF bigram: student vs question
        f10 - Unique words ratio (vocabulary richness)
        f11 - Originality score (own words beyond ideal+question)

    Returns:
        List of 11 floats
    """
    q, i, s = question, ideal_answer, student_answer

    # Semantic similarity — unigram
    f1 = tfidf_sim(s, i, (1, 1))
    f2 = tfidf_sim(s, q, (1, 1))
    f3 = tfidf_sim(i, q, (1, 1))
    f4 = (f1 + f2) / 2

    # Keyword coverage
    i_kw = extract_keywords(i)
    s_kw = extract_keywords(s)
    q_kw = extract_keywords(q)
    f5   = len(s_kw & i_kw) / max(len(i_kw), 1)
    f6   = len(s_kw & q_kw) / max(len(q_kw), 1)
    f7   = len(i_kw - s_kw) / max(len(i_kw), 1)

    # Semantic similarity — bigram
    f8  = tfidf_sim(s, i, (2, 2))
    f9  = tfidf_sim(s, q, (2, 2))

    # Vocabulary features
    s_words = s.lower().split()
    f10 = len(set(s_words)) / max(len(s_words), 1)
    f11 = len(s_kw - i_kw - q_kw) / max(len(s_kw), 1)

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11]


# Feature names — same order as extract_features output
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