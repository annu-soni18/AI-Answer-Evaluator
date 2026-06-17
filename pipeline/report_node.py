# pipeline/report_node.py
# Generates PDF evaluation report using ReportLab

import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable
)


def generate_report(results: list, student_name: str = "Student",
                    output_path: str = "outputs/reports/report.pdf") -> str:
    """
    Generates a PDF evaluation report.

    Args:
        results:      List of scored + feedback qa dicts
        student_name: Student's name for the report
        output_path:  Where to save the PDF

    Returns:
        Path to generated PDF
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    doc    = SimpleDocTemplate(output_path, pagesize=A4,
                               topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story  = []

    # ── Title ─────────────────────────────────────────────────────────
    title_style = ParagraphStyle(
        "Title",
        parent    = styles["Title"],
        fontSize  = 20,
        textColor = colors.HexColor("#1a1a2e"),
        spaceAfter= 6
    )
    story.append(Paragraph("Answer Evaluation Report", title_style))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=colors.HexColor("#e07b39")))
    story.append(Spacer(1, 12))

    # ── Student info ──────────────────────────────────────────────────
    info_style = ParagraphStyle(
        "Info",
        parent   = styles["Normal"],
        fontSize = 11,
        textColor= colors.HexColor("#444444")
    )
    date = datetime.now().strftime("%d %B %Y, %I:%M %p")
    story.append(Paragraph(f"<b>Student:</b> {student_name}", info_style))
    story.append(Paragraph(f"<b>Date:</b> {date}", info_style))
    story.append(Spacer(1, 12))

    # ── Summary ───────────────────────────────────────────────────────
    total_scored = sum(r["predicted_marks"] for r in results)
    total_max    = sum(r["max_marks"] for r in results)
    percentage   = round((total_scored / total_max) * 100) if total_max > 0 else 0

    if percentage >= 75:   grade = "A"
    elif percentage >= 60: grade = "B"
    elif percentage >= 45: grade = "C"
    elif percentage >= 35: grade = "D"
    else:                  grade = "F"

    summary_data = [
        ["Total Marks", "Percentage", "Grade"],
        [f"{total_scored} / {total_max}", f"{percentage}%", grade]
    ]
    summary_table = Table(summary_data, colWidths=[2*inch, 2*inch, 2*inch])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 12),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("BACKGROUND",  (0,1), (-1,1), colors.HexColor("#f5f5f5")),
        ("FONTNAME",    (0,1), (-1,1), "Helvetica-Bold"),
        ("FONTSIZE",    (0,1), (-1,1), 14),
        ("GRID",        (0,0), (-1,-1), 1, colors.HexColor("#dddddd")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f9f9f9")]),
        ("TOPPADDING",  (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0),(-1,-1), 8),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 20))

    # ── Per question results ──────────────────────────────────────────
    section_style = ParagraphStyle(
        "Section",
        parent    = styles["Heading2"],
        fontSize  = 13,
        textColor = colors.HexColor("#1a1a2e"),
        spaceAfter= 8
    )
    story.append(Paragraph("Question-wise Evaluation", section_style))

    q_style = ParagraphStyle(
        "Q", parent=styles["Normal"],
        fontSize=10, textColor=colors.HexColor("#333333"), spaceAfter=4
    )
    fb_style = ParagraphStyle(
        "FB", parent=styles["Normal"],
        fontSize=10, textColor=colors.HexColor("#555555"),
        leftIndent=10, spaceAfter=10
    )

    for r in results:
        pct   = round((r["predicted_marks"] / r["max_marks"]) * 100)
        color = "#2ecc71" if pct >= 60 else "#e07b39" if pct >= 40 else "#e74c3c"

        story.append(Paragraph(
            f"<b>Q{r['q_no']}.</b> {r['question'][:120]}...",
            q_style
        ))

        marks_data = [[
            f"Marks: {r['predicted_marks']} / {r['max_marks']}",
            f"Score: {pct}%"
        ]]
        marks_table = Table(marks_data, colWidths=[3*inch, 3*inch])
        marks_table.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,-1), colors.HexColor(color)),
            ("TEXTCOLOR",    (0,0), (-1,-1), colors.white),
            ("FONTNAME",     (0,0), (-1,-1), "Helvetica-Bold"),
            ("FONTSIZE",     (0,0), (-1,-1), 11),
            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
            ("TOPPADDING",   (0,0), (-1,-1), 6),
            ("BOTTOMPADDING",(0,0), (-1,-1), 6),
        ]))
        story.append(marks_table)
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<i>{r.get('feedback', '')}</i>", fb_style))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=colors.HexColor("#eeeeee")))
        story.append(Spacer(1, 6))

    doc.build(story)
    print(f"[REPORT] PDF saved → {output_path}")
    return output_path


# ── Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_results = [
        {
            "q_no": 1, "question": "Explain photosynthesis.",
            "max_marks": 5, "predicted_marks": 3.5,
            "feedback": "Good understanding of basic concept. Missed chloroplast and chlorophyll details."
        },
        {
            "q_no": 2, "question": "What is Newton's second law?",
            "max_marks": 5, "predicted_marks": 4.5,
            "feedback": "Excellent answer. Correctly stated F=ma with good explanation."
        }
    ]
    path = generate_report(test_results, student_name="Annu Soni")
    print(f"Report generated: {path}")