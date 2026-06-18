
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import tempfile
import zipfile
import pandas as pd
from database.db import (
    create_tables, save_evaluation, get_all_evaluations,
    get_evaluation_details, update_marks
)
from pipeline.graph import run_evaluation_pipeline
from utils.helpers import grade, score_color, name_from_file, save_temp

st.set_page_config(
    page_title="Answer Evaluator",
    page_icon="📋",
    layout="wide"
)

st.markdown("""
<style>
    .main .block-container {
        max-width: 860px !important;
        padding: 3rem 2rem 6rem 2rem !important;
        margin: 0 auto !important;
    }
    section[data-testid="stSidebar"] { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .stDeployButton { display: none; }

    h1 { font-size: 46px !important; font-weight: 700 !important; }
    h2 { font-size: 28px !important; font-weight: 600 !important; }
    h3 { font-size: 20px !important; font-weight: 600 !important; }

    .stTextInput input {
        font-size: 16px !important;
        padding: 12px 16px !important;
        border-radius: 8px !important;
    }
    .stButton button {
        font-size: 16px !important;
        padding: 14px 0 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 15px !important;
        padding: 12px 24px !important;
    }
    .stExpander summary {
        font-size: 15px !important;
        padding: 14px 16px !important;
    }
    .stSelectbox > div > div {
        font-size: 15px !important;
    }
    .stNumberInput input {
        font-size: 15px !important;
    }
    div[data-testid="metric-container"] {
        background: #111111;
        border: 1px solid #1e1e1e;
        border-radius: 10px;
        padding: 16px 20px;
    }
    div[data-testid="metric-container"] label {
        font-size: 13px !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)

create_tables()

# ── Helpers ───────────────────────────────────────────────────────────
# def save_temp(f):
#     ext = "." + f.name.split(".")[-1].lower()
#     with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as t:
#         t.write(f.read())
#         return t.name

# def name_from_file(filename):
#     n = filename.rsplit(".", 1)[0]
#     return n.replace("_", " ").replace("-", " ").strip().title()

# def grade(pct):
#     if pct >= 75: return "A"
#     if pct >= 60: return "B"
#     if pct >= 45: return "C"
#     if pct >= 35: return "D"
#     return "F"

# def score_color(pct):
#     if pct >= 60: return "#4ade80"
#     if pct >= 40: return "#facc15"
#     return "#f87171"

# ── Header ────────────────────────────────────────────────────────────
st.markdown("<div style='height:5px'></div>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; margin-bottom:40px;'>
 <div style='font-size:12px; font-weight:700; letter-spacing:4px;
                text-transform:uppercase; color:#4f8ef7; margin-bottom:14px;'>
        AI POWERED
    </div>
    <div style='font-size:40px; font-weight:800; color:#ffffff;
                letter-spacing:-1.5px; line-height:0; margin-bottom:30px;'>
        Answer Evaluator
    </div>
    <div style='font-size:17px; color:#555555; line-height:1.7;'>
        Upload question papers and student answer sheets.<br>
        Get instant AI evaluation with marks and detailed feedback.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["   Evaluate  ", "   History  "])


# ════════════════════════════════════════
# Tab 1 — Evaluate
# ════════════════════════════════════════
with tab1:

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    class_name = st.text_input(
        "Class / Assignment Name",
        placeholder="e.g.  CSE-AIML  "
    )

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### Question Paper")
        qp = st.file_uploader(
            "Upload question paper",
            type=["jpg","jpeg","png","webp","pdf"],
            key="qp",
            label_visibility="collapsed"
        )
        if qp:
            if qp.type == "application/pdf":
                st.success(f"📄  {qp.name}")
            else:
                st.image(qp, use_column_width=True)

    with col2:
        st.markdown("#### Answer Sheets")
        st.caption("i.e.  Annu_Soni.jpg ")
        sheets = st.file_uploader(
            "Upload answer sheets",
            type=["jpg","jpeg","png","webp","pdf"],
            key="as",
            label_visibility="collapsed",
            accept_multiple_files=True
        )
        if sheets:
            for s in sheets:
                st.success(f"📄  {s.name}  →  {name_from_file(s.name)}")

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    evaluate = st.button(
        "Start Evaluation",
        use_container_width=True,
        type="primary"
    )

    if evaluate:
        if not class_name.strip():
            st.warning("Please enter a class or assignment name.")
        elif not qp:
            st.warning("Please upload the question paper.")
        elif not sheets:
            st.warning("Please upload at least one answer sheet.")
        else:
            qp_path     = save_temp(qp)
            all_results = []
            pdf_paths   = []
            failed      = []

            bar    = st.progress(0)
            status = st.empty()

            for idx, sheet in enumerate(sheets):
                sname = name_from_file(sheet.name)
                bar.progress(idx / len(sheets))
                status.caption(
                    f"Evaluating {sname}  ·  {idx+1} of {len(sheets)}"
                )
                apath = save_temp(sheet)
                try:
                    out = (
                        f"outputs/reports/"
                        f"{class_name.replace(' ','_')}_"
                        f"{sname.replace(' ','_')}.pdf"
                    )
                    result = run_evaluation_pipeline(
                        question_paper_path=qp_path,
                        answer_sheet_path=apath,
                        student_name=sname,
                        output_pdf_path=out
                    )
                    ev_id = save_evaluation(
                        class_name=class_name.strip(),
                        student_name=sname,
                        results=result["results"],
                        pdf_path=result["pdf_path"]
                    )
                    result["evaluation_id"] = ev_id
                    result["student_name"]  = sname
                    all_results.append(result)
                    if os.path.exists(result["pdf_path"]):
                        pdf_paths.append(result["pdf_path"])
                except Exception as e:
                    failed.append((sname, str(e)))
                finally:
                    if os.path.exists(apath):
                        os.unlink(apath)

            if os.path.exists(qp_path):
                os.unlink(qp_path)

            bar.progress(1.0)
            status.empty()

            if all_results:
                st.session_state["results"] = all_results
                st.session_state["cls"]     = class_name.strip()
                st.session_state["pdfs"]    = pdf_paths
                st.session_state["failed"]  = failed
                st.rerun()

    # ── Results ──────────────────────────────────────────────────────
    if "results" in st.session_state:
        results   = st.session_state["results"]
        cls       = st.session_state["cls"]
        pdf_paths = st.session_state.get("pdfs", [])
        failed    = st.session_state.get("failed", [])

        st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)

        st.markdown(f"""
        <div style='margin-bottom:28px;'>
            <div style='font-size:12px; font-weight:700; letter-spacing:3px;
                        text-transform:uppercase; color:#4f8ef7; margin-bottom:8px;'>
                Results
            </div>
            <div style='font-size:28px; font-weight:700; color:#ffffff;'>
                {cls}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Stats
        scores = [r["percentage"] for r in results]
        avg    = round(sum(scores) / len(scores), 1)
        top    = max(results, key=lambda x: x["percentage"])
        low    = min(results, key=lambda x: x["percentage"])

        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("Students",  len(results))
        with c2: st.metric("Average",   f"{avg}%")
        with c3: st.metric("Highest",   f"{top['percentage']}%")
        with c4: st.metric("Lowest",    f"{low['percentage']}%")

        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

        for res in sorted(
            results,
            key=lambda x: x["percentage"],
            reverse=True
        ):
            pct   = res["percentage"]
            ev_id = res["evaluation_id"]
            sname = res["student_name"]

            with st.expander(
                f"{sname}   ·   "
                f"{res['total']} / {res['max_total']}   ·   "
                f"{pct}%   ·   Grade {grade(pct)}"
            ):
                for r in res["results"]:
                    q_pct = round(
                        r['predicted_marks'] / r['max_marks'] * 100
                    )
                    qcol = score_color(q_pct)

                    st.markdown(f"""
<div style='background:#111111; border:1px solid #1e1e1e;
            border-radius:12px; margin-bottom:16px; overflow:hidden;'>
  <div style='display:flex; justify-content:space-between;
              align-items:flex-start; padding:20px 24px;
              border-bottom:1px solid #1e1e1e;'>
    <div style='flex:1; padding-right:24px;'>
      <div style='font-size:11px; color:#4f8ef7; font-weight:700;
                  letter-spacing:2px; text-transform:uppercase;
                  margin-bottom:8px;'>
        Question {r['q_no']}
      </div>
      <div style='font-size:15px; color:#cccccc; line-height:1.6;'>
        {r['question'][:130]}...
      </div>
    </div>
    <div style='text-align:center; min-width:80px;'>
      <div style='font-size:36px; font-weight:800;
                  color:{qcol}; line-height:1;'>
        {r['predicted_marks']}
      </div>
      <div style='font-size:14px; color:#444444; margin-top:4px;'>
        / {r['max_marks']}
      </div>
    </div>
  </div>
  <div style='padding:16px 24px;'>
    <div style='font-size:11px; color:#444444; font-weight:700;
                letter-spacing:2px; text-transform:uppercase;
                margin-bottom:10px;'>
      Feedback
    </div>
    <div style='font-size:14px; color:#888888; line-height:1.8;'>
      {r.get('feedback', '')}
    </div>
  </div>
</div>
                    """, unsafe_allow_html=True)

                    oc1, oc2, oc3 = st.columns([5, 2, 1])
                    with oc1:
                        st.caption(
                            f"Override marks for Q{r['q_no']} if needed"
                        )
                    with oc2:
                        new_m = st.number_input(
                            "m",
                            min_value=0.0,
                            max_value=float(r["max_marks"]),
                            value=float(r["predicted_marks"]),
                            step=0.5,
                            key=f"ov_{ev_id}_{r['q_no']}",
                            label_visibility="collapsed"
                        )
                    with oc3:
                        if st.button(
                            "Save",
                            key=f"sv_{ev_id}_{r['q_no']}"
                        ):
                            nt, np_ = update_marks(
                                ev_id, r["q_no"], new_m
                            )
                            st.success(f"Saved — {nt} ({np_}%)")

                    st.markdown(
                        "<div style='height:8px'></div>",
                        unsafe_allow_html=True
                    )

                st.divider()

                pdf = res.get("pdf_path", "")
                if os.path.exists(pdf):
                    with open(pdf, "rb") as f:
                        st.download_button(
                            "  Download PDF Report",
                            data=f.read(),
                            file_name=f"{sname}_report.pdf",
                            mime="application/pdf",
                            key=f"dl_{ev_id}"
                        )

        if len(results) > 1:
            st.markdown(
                "<div style='height:16px'></div>",
                unsafe_allow_html=True
            )
            bc1, bc2 = st.columns(2)
            with bc1:
                rows = [{
                    "Student":    r["student_name"],
                    "Total":      r["total"],
                    "Max":        r["max_total"],
                    "Percentage": r["percentage"],
                    "Grade":      grade(r["percentage"])
                } for r in results]
                st.download_button(
                    " Class Summary (CSV)",
                    data=pd.DataFrame(rows).to_csv(index=False),
                    file_name=f"{cls}_summary.csv",
                    mime="text/csv",
                    key="dl_csv"
                )
            with bc2:
                if pdf_paths:
                    zp = f"outputs/reports/{cls}_all.zip"
                    os.makedirs("outputs/reports", exist_ok=True)
                    with zipfile.ZipFile(zp, "w") as zf:
                        for p in pdf_paths:
                            if os.path.exists(p):
                                zf.write(p, os.path.basename(p))
                    with open(zp, "rb") as f:
                        st.download_button(
                            "  All PDFs (ZIP)",
                            data=f.read(),
                            file_name=f"{cls}_reports.zip",
                            mime="application/zip",
                            key="dl_zip"
                        )

        if failed:
            for name, err in failed:
                st.error(f"Failed — {name}: {err}")


# ════════════════════════════════════════
# Tab 2 — History
# ════════════════════════════════════════
with tab2:

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    history = get_all_evaluations()

    if not history:
        st.markdown("""
        <div style='text-align:center; padding:80px 0; color:#333333;'>
            <div style='font-size:48px; margin-bottom:16px;'></div>
            <div style='font-size:18px; color:#444444;'>
                No evaluations yet.
            </div>
            <div style='font-size:15px; color:#333333; margin-top:8px;'>
                Go to Evaluate tab to get started.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        classes = {}
        for ev in history:
            cls = ev.get("class_name") or "Uncategorized"
            classes.setdefault(cls, []).append(ev)

        for cls_name, evals in classes.items():
            avg_pct = round(
                sum(e["percentage"] for e in evals) / len(evals), 1
            )

            with st.expander(
                f"{cls_name}   ·   "
                f"{len(evals)} student(s)   ·   "
                f"Avg {avg_pct}%"
            ):
                table = [{
                    "Rank":    i + 1,
                    "Student": e["student_name"],
                    "Marks":   f"{e['total_marks']} / {e['max_marks']}",
                    "Score":   f"{e['percentage']}%",
                    "Grade":   grade(e["percentage"]),
                    "Date":    e["created_at"][:10]
                } for i, e in enumerate(
                    sorted(
                        evals,
                        key=lambda x: x["percentage"],
                        reverse=True
                    )
                )]

                st.dataframe(
                    pd.DataFrame(table),
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()
                st.markdown("#### View Student Breakdown")

                names    = [e["student_name"] for e in evals]
                selected = st.selectbox(
                    "Student",
                    ["— select a student —"] + names,
                    key=f"sel_{cls_name}",
                    label_visibility="collapsed"
                )

                if selected != "— select a student —":
                    ev      = next(
                        e for e in evals
                        if e["student_name"] == selected
                    )
                    details = get_evaluation_details(ev["id"])
                    pct     = ev["percentage"]

                    st.markdown(
                        f"**{selected}** — "
                        f"{ev['total_marks']} / {ev['max_marks']} "
                        f"({pct}%) — Grade {grade(pct)}"
                    )
                    st.markdown(
                        "<div style='height:16px'></div>",
                        unsafe_allow_html=True
                    )

                    for q in details["questions"]:
                        q_pct = round(
                            q['final_marks'] / q['max_marks'] * 100
                        )
                        qcol  = score_color(q_pct)
                        badge = "  ✏️" if q["overridden"] else ""

                        st.markdown(f"""
<div style='background:#111111; border:1px solid #1e1e1e;
            border-radius:12px; margin-bottom:16px; overflow:hidden;'>
  <div style='display:flex; justify-content:space-between;
              align-items:flex-start; padding:20px 24px;
              border-bottom:1px solid #1e1e1e;'>
    <div style='flex:1; padding-right:24px;'>
      <div style='font-size:11px; color:#4f8ef7; font-weight:700;
                  letter-spacing:2px; text-transform:uppercase;
                  margin-bottom:8px;'>
        Question {q['q_no']}
      </div>
      <div style='font-size:15px; color:#cccccc; line-height:1.6;'>
        {q['question'][:130]}...
      </div>
    </div>
    <div style='text-align:center; min-width:80px;'>
      <div style='font-size:36px; font-weight:800;
                  color:{qcol}; line-height:1;'>
        {q['final_marks']}{badge}
      </div>
      <div style='font-size:14px; color:#444444; margin-top:4px;'>
        / {q['max_marks']}
      </div>
    </div>
  </div>
  <div style='padding:16px 24px;'>
    <div style='font-size:11px; color:#444444; font-weight:700;
                letter-spacing:2px; text-transform:uppercase;
                margin-bottom:10px;'>
      Feedback
    </div>
    <div style='font-size:14px; color:#888888; line-height:1.8;'>
      {q['feedback']}
    </div>
  </div>
</div>
                        """, unsafe_allow_html=True)

                        hc1, hc2, hc3 = st.columns([5, 2, 1])
                        with hc1:
                            st.caption(f"Override Q{q['q_no']}")
                        with hc2:
                            new_m = st.number_input(
                                "hm",
                                min_value=0.0,
                                max_value=float(q["max_marks"]),
                                value=float(q["final_marks"]),
                                step=0.5,
                                key=f"h_ov_{ev['id']}_{q['q_no']}",
                                label_visibility="collapsed"
                            )
                        with hc3:
                            if st.button(
                                "Save",
                                key=f"h_sv_{ev['id']}_{q['q_no']}"
                            ):
                                nt, np_ = update_marks(
                                    ev["id"], q["q_no"], new_m
                                )
                                st.success(f"Saved — {nt} ({np_}%)")

                        st.markdown(
                            "<div style='height:8px'></div>",
                            unsafe_allow_html=True
                        )