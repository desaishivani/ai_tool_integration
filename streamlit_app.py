import io
from pathlib import Path

import pandas as pd
import streamlit as st

CSV_PATH = Path("data/processed/insights.csv")

@st.cache_data
def load_data(csv_path: Path):
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    for col in ["filename", "summary", "keyphrases", "sentiment", "source", "quality_flags"]:
        if col in df.columns:
            df[col] = df[col].fillna("")
    numeric_cols = ["sentiment_confidence", "char_count", "risk_keywords_hits", "risk_score"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df

def download_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")

def main():
    st.set_page_config(page_title="AI Tool Integration – Insights", layout="wide")
    st.title("AI Tool Integration – Insights Dashboard")
    st.caption("Summaries, key phrases, sentiment, quality flags, and a small risk signal.")

    df = load_data(CSV_PATH)
    if df is None or df.empty:
        st.warning("No data found. Run the pipeline first: `python scripts/pipeline.py`.")
        st.stop()

    # ---- SIDEBAR FILTERS ----
    st.sidebar.header("Filters")

    # sentiment
    sentiments = sorted(df["sentiment"].dropna().unique().tolist()) if "sentiment" in df else []
    selected_sentiments = st.sidebar.multiselect(
        "Sentiment", options=sentiments, default=sentiments if sentiments else []
    )

    # confidence
    conf_range = st.sidebar.slider(
        "Sentiment confidence",
        min_value=0.0, max_value=1.0, value=(0.0, 1.0), step=0.01
    )

    # source
    sources = sorted(df["source"].dropna().unique().tolist()) if "source" in df else []
    selected_sources = st.sidebar.multiselect(
        "Source", options=sources, default=sources if sources else []
    )

    # risk
    risk_min, risk_max = float(df["risk_score"].min()), float(df["risk_score"].max())
    if risk_min == risk_max:
        # Give it a small buffer so slider works
        risk_min = risk_min - 0.5
        risk_max = risk_max + 0.5

    risk_range = st.sidebar.slider(
        "Risk score range",
        min_value=risk_min, max_value=risk_max,
        value=(risk_min, risk_max), step=0.5
    )


    # text + length
    search_text = st.sidebar.text_input("Search in summary or keyphrases", value="")
    min_chars = st.sidebar.number_input("Min char count", min_value=0, value=0, step=50)

    # quality flags
    flag_filter = st.sidebar.multiselect(
        "Require any quality flag",
        options=["too_short", "low_conf", "empty_keyphrases"],
        default=[]
    )

    # ---- APPLY FILTERS ----
    filtered = df.copy()

    if selected_sentiments:
        filtered = filtered[filtered["sentiment"].isin(selected_sentiments)]
    if selected_sources:
        filtered = filtered[filtered["source"].isin(selected_sources)]

    filtered = filtered[
        (filtered["sentiment_confidence"] >= conf_range[0]) &
        (filtered["sentiment_confidence"] <= conf_range[1]) &
        (filtered["risk_score"] >= risk_range[0]) &
        (filtered["risk_score"] <= risk_range[1]) &
        (filtered["char_count"] >= min_chars)
    ]

    if search_text.strip():
        s = search_text.strip().lower()
        filtered = filtered[
            filtered["summary"].str.lower().str.contains(s, na=False) |
            filtered["keyphrases"].str.lower().str.contains(s, na=False)
        ]

    if flag_filter:
        filtered = filtered[
            filtered["quality_flags"].apply(lambda x: any(f in str(x) for f in flag_filter))
        ]

    # ---- KPIs ----
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Documents", len(filtered))
    k2.metric("Avg confidence", f"{filtered['sentiment_confidence'].mean():.2f}" if not filtered.empty else "0.00")
    k3.metric("Avg risk score", f"{filtered['risk_score'].mean():.2f}" if not filtered.empty else "0.00")
    if "sentiment" in filtered.columns and not filtered.empty:
        top_sent = filtered["sentiment"].value_counts().idxmax()
        k4.metric("Most common sentiment", top_sent)
    else:
        k4.metric("Most common sentiment", "N/A")

    # ---- CHARTS ----
    st.subheader("Distribution by sentiment")
    if "sentiment" in filtered.columns and not filtered.empty:
        st.bar_chart(filtered["sentiment"].value_counts())
    else:
        st.info("No sentiment data to chart.")

    st.subheader("Average risk score by source")
    if "source" in filtered.columns and not filtered.empty:
        src_group = filtered.groupby("source")["risk_score"].mean().sort_values()
        st.bar_chart(src_group)
    else:
        st.info("No source data to chart.")

    # ---- TABLE ----
    st.subheader("Records")
    show_cols = [c for c in [
        "filename", "source", "summary", "keyphrases",
        "sentiment", "sentiment_confidence",
        "char_count", "risk_keywords_hits", "risk_score", "quality_flags"
    ] if c in filtered.columns]
    st.dataframe(filtered[show_cols], use_container_width=True)

    # ---- DOWNLOAD ----
    st.download_button(
        "Download filtered CSV",
        data=download_bytes(filtered),
        file_name="insights_filtered.csv",
        mime="text/csv",
    )

    with st.expander("About this app"):
        st.write(
            "This dashboard loads `data/processed/insights.csv` produced by `python scripts/pipeline.py`. "
            "Filters include sentiment, confidence, source, risk score, length, keyword search, and quality flags."
        )

if __name__ == "__main__":
    main()
