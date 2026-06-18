# pipeline/ocr_node.py
# Reads question paper + answer sheet via Groq Vision
# Handles: JPG, PNG, PDF, WEBP
# Handles: answers written in random order, only question numbers
from utils.helpers import encode_image


import os
import json
import base64
import requests
from dotenv import load_dotenv
from PIL import Image
import io

load_dotenv()


# def encode_image(image_path: str) -> tuple:
#     """
#     Convert any image format to JPEG base64.
#     Groq Vision works best with JPEG.
#     Handles: jpg, jpeg, png, webp, pdf (first page)
#     """
#     ext = image_path.lower().split(".")[-1]

#     if ext == "pdf":
#         # Convert PDF first page to image
#         try:
#             import fitz  # PyMuPDF
#             doc  = fitz.open(image_path)
#             page = doc[0]
#             pix  = page.get_pixmap(dpi=200)
#             img_bytes = pix.tobytes("jpeg")
#             doc.close()
#         except ImportError:
#             raise Exception(
#                 "PDF support needs PyMuPDF. Run: pip install pymupdf"
#             )
#     else:
#         # Open image and convert to JPEG
#         with Image.open(image_path) as img:
#             if img.mode != "RGB":
#                 img = img.convert("RGB")
#             buffer = io.BytesIO()
#             img.save(buffer, format="JPEG", quality=95)
#             img_bytes = buffer.getvalue()

#     b64 = base64.b64encode(img_bytes).decode("utf-8")
#     return b64, "image/jpeg"


def call_groq_vision(prompt: str, image_base64: str,
                     mime_type: str = "image/jpeg") -> str:
    """Call Groq Vision API."""
    api_key = os.getenv("GROQ_API_KEY")

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }],
            "temperature": 0.1,
            "max_tokens": 1500
        }
    )

    response_json = response.json()
    print(f"[GROQ VISION] Status: {response.status_code}")

    if "choices" not in response_json:
        error_msg = response_json.get("error", {}).get(
            "message", str(response_json)
        )
        raise Exception(f"Groq Vision error: {error_msg}")

    return response_json["choices"][0]["message"]["content"]


def extract_questions_from_paper(image_path: str) -> list:
    """Extract questions and marks from question paper."""
    print("[OCR] Reading question paper ...")
    image_b64, mime_type = encode_image(image_path)

    prompt = """Read this question paper image carefully.
Extract ALL questions with their marks.

Return ONLY a JSON array:
[
  {"q_no": 1, "question": "full question text", "max_marks": 4},
  {"q_no": 2, "question": "full question text", "max_marks": 4}
]

Rules:
- Extract every question number and full question text
- Get marks from [4 Marks] or (4 Marks) notation
- If no marks visible, use 5 as default
- Return ONLY the JSON array, no other text"""

    raw       = call_groq_vision(prompt, image_b64, mime_type)
    raw       = raw.strip()
    start     = raw.find("[")
    end       = raw.rfind("]") + 1
    questions = json.loads(raw[start:end])

    print(f"[OCR] Found {len(questions)} questions")
    return questions


def extract_answers_from_sheet(image_path: str, questions: list) -> list:
    """
    Extract student answers from answer sheet.
    Handles answers written in random order.
    Students may only write question numbers, not question text.
    """
    print("[OCR] Reading answer sheet ...")
    image_b64, mime_type = encode_image(image_path)

    q_nos      = [str(q["q_no"]) for q in questions]
    q_list_str = ", ".join(q_nos)

    prompt = f"""Read this student answer sheet carefully.

The student has answered questions: {q_list_str}
Note: Students may write answers in ANY ORDER and only write question numbers (Q1, Q2 etc), not the full question.

Extract each answer mapped to its question number.

Return ONLY a JSON array:
[
  {{"q_no": 1, "student_answer": "complete answer text for Q1"}},
  {{"q_no": 2, "student_answer": "complete answer text for Q2"}}
]

Rules:
- Find each question number written by student
- Extract ALL text written under that question number as the answer
- Include bullet points, diagrams described in text, everything
- If a question is not attempted, use empty string ""
- Answers can be in any order — map them to correct q_no
- Return ONLY the JSON array, no other text"""

    raw     = call_groq_vision(prompt, image_b64, mime_type)
    raw     = raw.strip()
    start   = raw.find("[")
    end     = raw.rfind("]") + 1
    answers = json.loads(raw[start:end])

    print(f"[OCR] Found {len(answers)} answers")
    return answers


def run_ocr(question_paper_path: str, answer_sheet_path: str) -> list:
    """Main OCR — reads both images, returns merged list."""
    questions  = extract_questions_from_paper(question_paper_path)
    answers    = extract_answers_from_sheet(answer_sheet_path, questions)
    answer_map = {a["q_no"]: a["student_answer"] for a in answers}

    combined = []
    for q in questions:
        combined.append({
            "q_no":           q["q_no"],
            "question":       q["question"],
            "max_marks":      q["max_marks"],
            "student_answer": answer_map.get(q["q_no"], "")
        })

    print(f"[OCR] Done — {len(combined)} pairs ready")
    return combined