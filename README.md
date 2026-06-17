# Answer Evaluator — AI Automated Answer Checking System

## Project Structure
```
answer-evaluator/
├── data/
│   ├── raw/                  ← Place training_set_rel3.tsv here
│   ├── processed/            ← Generated CSV after processing
│   └── models/               ← Trained ML model saved here
├── dataset/
│   ├── prompts.py            ← ASAP 8 prompts hardcoded
│   ├── build_dataset.py      ← Step 1: TSV → enriched CSV
│   └── feature_engineering.py← Step 2: CSV → feature matrix
├── training/
│   ├── train_model.py        ← Step 3: Train + save model
│   └── evaluate_model.py     ← Step 4: RMSE + feature importance
├── pipeline/
│   ├── ocr_node.py           ← Gemini Vision OCR
│   ├── ideal_ans_node.py     ← Groq ideal answer generation
│   ├── score_node.py         ← Load model → predict marks
│   ├── feedback_node.py      ← Groq feedback generation
│   ├── report_node.py        ← PDF report generation
│   └── graph.py              ← LangGraph orchestration
├── app/
│   └── main.py               ← Streamlit UI
├── database/
│   └── db.py                 ← SQLite setup + queries
├── utils/
│   └── helpers.py            ← Shared utility functions
└── outputs/reports/          ← Generated PDF reports
```

## Setup
1. Place `training_set_rel3.tsv` in `data/raw/`
2. Add your API keys to `.env`
3. Install dependencies: `pip install -r requirements.txt`
4. Run dataset builder: `python dataset/build_dataset.py`
5. Train model: `python training/train_model.py`
6. Launch app: `streamlit run app/main.py`

## Dataset
Download from: https://www.kaggle.com/c/asap-aes/data
File needed: training_set_rel3.tsv → place in data/raw/

## API Keys needed
- GROQ_API_KEY → https://console.groq.com
- GEMINI_API_KEY → https://aistudio.google.com
