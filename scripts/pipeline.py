import os
import re
import sqlite3
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# NLP libs
import nltk
from transformers import pipeline
import yake

# --- one-time downloads (safe if run multiple times) ---
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
PROC_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = PROC_DIR / "insights.csv"
DB_PATH = PROC_DIR / "insights.db"
TABLE_NAME = "documents"

# -------- config --------
RISK_KEYWORDS = [
    "refund", "chargeback", "cancel", "cancellation", "bot", "spam",
    "outage", "downtime", "fraud", "dispute", "breach", "scam"
]
LOW_CONF_THRESHOLD = 0.70
MIN_SUMMARY_CHARS = 40

# ------------ helpers ------------
def read_txt_files(raw_dir: Path):
    files = sorted([p for p in raw_dir.glob("*.txt")])
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            text = p.read_text(errors="ignore")
        yield p.name, text

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text

def infer_source_from_filename(fname: str) -> str:
    f = fname.lower()
    if "support" in f or "ticket" in f or "chat" in f:
        return "support"
    if "meeting" in f or "notes" in f:
        return "meeting"
    if "billing" in f or "invoice" in f:
        return "billing"
    if "signup" in f or "onboarding" in f:
        return "signup"
    return "other"

def count_risk_keywords(text: str) -> int:
    t = text.lower()
    return sum(1 for kw in RISK_KEYWORDS if kw in t)

def init_models():
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, top=10)
    return summarizer, sentiment, kw_extractor

def summarize_text(summarizer, text: str) -> str:
    max_in_chars = 2000
    snippet = text[:max_in_chars]
    out = summarizer(snippet, max_length=120, min_length=30, do_sample=False)
    return out[0]["summary_text"].strip()

def extract_keyphrases(kw_extractor, text: str):
    try:
        scored = kw_extractor.extract_keywords(text)
        phrases = [p for p, _ in sorted(scored, key=lambda x: x[1])]
        seen = set()
        unique = []
        for p in phrases:
            if p.lower() not in seen:
                unique.append(p)
                seen.add(p.lower())
        return unique[:10]
    except Exception:
        return []

def get_sentiment(sentiment_pipe, text: str):
    res = sentiment_pipe(text[:3000])[0]
    label = res.get("label", "NEUTRAL")
    score = float(res.get("score", 0.0))
    return label, score

def build_quality_flags(summary: str, keyphrases: list, conf: float) -> str:
    flags = []
    if len(summary or "") < MIN_SUMMARY_CHARS:
        flags.append("too_short")
    if conf < LOW_CONF_THRESHOLD:
        flags.append("low_conf")
    if not keyphrases:
        flags.append("empty_keyphrases")
    return ";".join(flags) if flags else ""

def compute_risk_score(sent_label: str, risk_hits: int, length: int) -> float:
    # Base from sentiment
    base = 1.0 if sent_label.upper() == "NEGATIVE" else 0.0
    # Keyword multiplier
    kw_part = 0.5 * risk_hits
    # Long complaint bonus (very long text often heavy issue)
    long_bonus = 0.5 if (length > 800 and sent_label.upper() == "NEGATIVE") else 0.0
    return round(base + kw_part + long_bonus, 2)

def to_records(summarizer, sentiment_pipe, kw_extractor):
    records = []
    for fname, raw in read_txt_files(RAW_DIR):
        raw = clean_text(raw)
        if not raw or len(raw) < 5:
            continue

        try:
            summary = summarize_text(summarizer, raw)
        except Exception as e:
            summary = f"[summary_failed] {e}"

        try:
            keyphrases = extract_keyphrases(kw_extractor, raw)
        except Exception as e:
            keyphrases = []

        try:
            s_label, s_score = get_sentiment(sentiment_pipe, raw)
        except Exception as e:
            s_label, s_score = "[sentiment_failed]", 0.0

        src = infer_source_from_filename(fname)
        risk_hits = count_risk_keywords(raw)
        qflags = build_quality_flags(summary, keyphrases, s_score)
        risk_score = compute_risk_score(s_label, risk_hits, len(raw))

        records.append({
            "filename": fname,
            "source": src,
            "summary": summary,
            "keyphrases": "; ".join(keyphrases) if keyphrases else "",
            "sentiment": s_label,
            "sentiment_confidence": round(s_score, 4),
            "char_count": len(raw),
            "risk_keywords_hits": risk_hits,
            "risk_score": risk_score,
            "quality_flags": qflags,
        })
    return records

def save_outputs(records):
    if not records:
        print("No records to save. Did you put .txt files in data/raw?")
        return

    df = pd.DataFrame(records)
    # CSV
    df.to_csv(CSV_PATH, index=False, encoding="utf-8")

    # SQLite
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)

    print(f"Saved {len(df)} rows")
    print(f"- CSV: {CSV_PATH}")
    print(f"- DB:  {DB_PATH} (table: {TABLE_NAME})")

def main():
    print("Initializing models (first time can take ~1-3 minutes)...")
    summarizer, sentiment_pipe, kw_extractor = init_models()
    print("Processing documents...")
    records = to_records(summarizer, sentiment_pipe, kw_extractor)
    save_outputs(records)

if __name__ == "__main__":
    main()
