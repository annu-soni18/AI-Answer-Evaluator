# pipeline/graph.py
# LangGraph orchestration — connects all pipeline nodes in sequence

from pipeline.ocr_node       import run_ocr
from pipeline.ideal_ans_node import generate_all_ideal_answers
from pipeline.score_node     import score_all_answers
from pipeline.feedback_node  import generate_all_feedback
from pipeline.report_node    import generate_report


def run_evaluation_pipeline(
    question_paper_path: str,
    answer_sheet_path:   str,
    student_name:        str = "Student",
    output_pdf_path:     str = "outputs/reports/report.pdf"
) -> dict:
    """
    Full evaluation pipeline — image in, PDF report out.

    Args:
        question_paper_path: Path to question paper image
        answer_sheet_path:   Path to student answer sheet image
        student_name:        Student name for the report
        output_pdf_path:     Where to save PDF report

    Returns:
        dict with results and pdf_path
    """
    print("\n" + "=" * 55)
    print("  Answer Evaluator — Evaluation Pipeline")
    print("=" * 55)

    # Node 1 — OCR
    print("\n[Node 1/5] OCR — Reading images ...")
    qa_pairs = run_ocr(question_paper_path, answer_sheet_path)

    # Node 2 — Ideal Answer Generation
    print("\n[Node 2/5] Generating ideal answers ...")
    enriched_qa = generate_all_ideal_answers(qa_pairs)

    # Node 3 — ML Scoring
    print("\n[Node 3/5] Scoring answers with ML model ...")
    scored_qa = score_all_answers(enriched_qa)

    # Node 4 — Feedback Generation
    print("\n[Node 4/5] Generating feedback ...")
    final_qa = generate_all_feedback(scored_qa)

    # Node 5 — PDF Report
    print("\n[Node 5/5] Generating PDF report ...")
    pdf_path = generate_report(final_qa, student_name, output_pdf_path)

    # Summary
    total_scored = sum(r["predicted_marks"] for r in final_qa)
    total_max    = sum(r["max_marks"] for r in final_qa)
    percentage   = round((total_scored / total_max) * 100)

    print("\n" + "=" * 55)
    print(f"  Evaluation Complete!")
    print(f"  Total : {total_scored} / {total_max} ({percentage}%)")
    print(f"  Report: {pdf_path}")
    print("=" * 55)

    return {
        "results":    final_qa,
        "pdf_path":   pdf_path,
        "total":      total_scored,
        "max_total":  total_max,
        "percentage": percentage
    }


# ── Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_evaluation_pipeline(
        question_paper_path = "sample_question_paper.jpg",
        answer_sheet_path   = "sample_answer_sheet.jpg",
        student_name        = "Annu Soni"
    )
    print(f"\nFinal Score: {result['total']}/{result['max_total']}")