# AI Tool Integration for Data Insights

LLM-powered pipeline that:
1) ingests .txt files,
2) makes summary, keyphrases, sentiment,
3) adds quality flags + risk score,
4) saves to SQLite + CSV,
5) shows a Streamlit dashboard.

## Quick start

```bash
# 1) create env
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\Activate

# 2) install deps
pip install -r requirements.txt

# 3) add data
# put .txt files in data/raw/

# 4) run pipeline
python scripts/pipeline.py

# 5) open dashboard
streamlit run streamlit_app.py
