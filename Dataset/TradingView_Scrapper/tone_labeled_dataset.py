"""
tone_labeler_free.py
=====================
Auto-labels 470 financial documents with monetary policy tone.
Uses FREE LLMs — no paid API key required.

Supported backends (auto-detected in priority order):
  1. Ollama     — local, fully offline, zero cost, zero limits
                  Install: https://ollama.com  then: ollama pull llama3.2
  2. Groq       — free cloud API, fastest (470 docs in ~2 min)
                  Sign up: https://console.groq.com  (no credit card)
                  Then: set GROQ_API_KEY environment variable
  3. Gemini     — free Google API, 15 req/min free tier
                  Sign up: https://aistudio.google.com
                  Then: set GEMINI_API_KEY environment variable
  4. OpenRouter — free models available (no credit card for free tier)
                  Sign up: https://openrouter.ai
                  Then: set OPENROUTER_API_KEY environment variable

Labels assigned:
  FOMC:     hawkish  | dovish  | neutral
  CPI/NFP:  hot      | cold    | neutral

Unified label (tone_unified column used for FinBERT training):
  hawkish + hot  → tightening
  dovish + cold  → easing
  neutral        → neutral

Outputs:
  documents_with_tone.csv     — doc-level, one row per document
  training_dataset_tone.csv   — sentence-level, ready for FinBERT v3

Usage:
  pip install requests pandas
  
  # Pick ONE of:
  export GROQ_API_KEY="your_groq_key"        # fastest
  export GEMINI_API_KEY="your_gemini_key"    # also fast
  export OPENROUTER_API_KEY="your_key"       # also free
  # OR install Ollama locally (no key needed)

  python tone_labeler_free.py
"""

import os
import re
import json
import time
import logging
import requests
import pandas as pd
from pathlib import Path

os.environ["GROQ_API_KEY"] = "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"
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

INPUT_FILE   = "training_dataset.csv"
DOC_OUTPUT   = "documents_with_tone.csv"
SENT_OUTPUT  = "training_dataset_tone.csv"

UNIFIED_MAP = {
    "hawkish": "tightening",
    "hot":     "tightening",
    "dovish":  "easing",
    "cold":    "easing",
    "neutral": "neutral",
}

VALID_FOMC  = {"hawkish", "dovish", "neutral"}
VALID_MACRO = {"hot", "cold", "neutral"}

# Max characters of document text to send (first ~400 tokens = summary section)
MAX_DOC_CHARS = 1400


# ─── PROMPTS (few-shot, works well on 3B-8B models) ──────────────────────────

FOMC_PROMPT = """Classify the Federal Reserve statement as: hawkish, dovish, or neutral.
hawkish = rate hikes / inflation concern
dovish  = rate cuts / growth or employment concern
neutral = balanced / holding steady / no clear bias

Examples:
"inflation remains well above 2% and continued firming is appropriate" → hawkish
"labor market conditions remain tight, supporting ongoing rate increases" → hawkish
"risks to economic outlook have increased, appropriate to lower the target range" → dovish
"economic activity expanding at modest pace, inflation has eased substantially" → dovish
"economic conditions evolving broadly as expected, monitoring incoming data" → neutral
"Committee will carefully monitor developments and adjust as appropriate" → neutral

Statement: {text}

Reply with one word only: hawkish, dovish, or neutral."""

MACRO_PROMPT = """Classify the {event_type} economic report as: hot, cold, or neutral.
hot     = strong growth / high inflation / tight labor market
cold    = weak growth / low inflation / slack labor market / job losses
neutral = on-trend / mixed signals / near long-run average

Examples:
"Total nonfarm payroll employment rose by 339,000 in May, unemployment rate fell" → hot
"Consumer Price Index rose 0.6 percent, shelter and food indexes up sharply" → hot
"Nonfarm payroll employment declined by 701,000, unemployment surged" → cold
"CPI fell 0.1 percent, energy index declined sharply for third month" → cold
"Employment changed little, unemployment rate unchanged at 3.7 percent" → neutral
"CPI rose 0.2 percent, consistent with recent monthly trend" → neutral

{event_type} Report: {text}

Reply with one word only: hot, cold, or neutral."""


# ─── BACKEND DETECTION ────────────────────────────────────────────────────────

def detect_backend() -> dict:
    """
    Auto-detects available free LLM backend.
    Returns dict with 'name', 'call_fn', and config.
    """
    # 1. Ollama (local)
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            # Pick best available model
            preferred = ["llama3.2:3b", "llama3.2", "llama3.1:8b", "llama3.1",
                         "mistral", "gemma2:2b", "gemma2", "phi3"]
            model = next((m for p in preferred for m in models if m.startswith(p)), None)
            if model is None and models:
                model = models[0]
            if model:
                log.info(f"Detected Ollama — using model: {model}")
                return {"name": "ollama", "model": model}
    except Exception:
        pass

    # 2. Groq (fastest free cloud option)
    if os.environ.get("GROQ_API_KEY"):
        log.info("Detected GROQ_API_KEY — using Groq (llama-3.1-8b-instant)")
        return {"name": "groq", "model": "llama-3.1-8b-instant"}

    # 3. Google Gemini
    if os.environ.get("GEMINI_API_KEY"):
        log.info("Detected GEMINI_API_KEY — using Gemini Flash")
        return {"name": "gemini", "model": "gemini-1.5-flash"}

    # 4. OpenRouter
    if os.environ.get("OPENROUTER_API_KEY"):
        log.info("Detected OPENROUTER_API_KEY — using OpenRouter free model")
        return {"name": "openrouter", "model": "meta-llama/llama-3.2-3b-instruct:free"}

    raise EnvironmentError(
        "\nNo free LLM backend found. Set up ONE of the following:\n\n"
        "Option A — Ollama (local, no limits):\n"
        "  1. Install: https://ollama.com/download\n"
        "  2. Run:     ollama pull llama3.2\n"
        "  3. Start:   ollama serve  (then re-run this script)\n\n"
        "Option B — Groq (fastest free cloud, no credit card):\n"
        "  1. Sign up: https://console.groq.com\n"
        "  2. Create API key → copy it\n"
        "  3. Run:     set GROQ_API_KEY=your_key_here  (Windows)\n"
        "              export GROQ_API_KEY=your_key_here  (Mac/Linux)\n\n"
        "Option C — Google Gemini (free tier):\n"
        "  1. Go to:   https://aistudio.google.com/app/apikey\n"
        "  2. Create API key → copy it\n"
        "  3. Run:     set GEMINI_API_KEY=your_key_here\n\n"
        "Option D — OpenRouter (free models):\n"
        "  1. Sign up: https://openrouter.ai\n"
        "  2. Create API key → copy it\n"
        "  3. Run:     set OPENROUTER_API_KEY=your_key_here\n"
    )


# ─── BACKEND CALLERS ──────────────────────────────────────────────────────────

def call_ollama(prompt: str, model: str) -> str | None:
    """Calls local Ollama instance."""
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model":  model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0,   # deterministic
                    "num_predict": 5,     # max 5 tokens (enough for one word)
                    "stop": ["\n", ".", ",", " "],
                },
            },
            timeout=60,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip().lower()
    except Exception as e:
        log.debug(f"Ollama error: {e}")
        return None


def call_groq(prompt: str, model: str) -> str | None:
    """Calls Groq free API."""
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 5,
                "temperature": 0.0,
            },
            timeout=30,
        )
        if r.status_code == 429:   # rate limit
            retry_after = int(r.headers.get("Retry-After", 2))
            log.debug(f"Groq rate limited — waiting {retry_after}s")
            time.sleep(retry_after)
            return None
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip().lower()
    except Exception as e:
        log.debug(f"Groq error: {e}")
        return None


def call_gemini(prompt: str, model: str) -> str | None:
    """Calls Google Gemini free API."""
    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": os.environ["GEMINI_API_KEY"]},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": 5,
                    "temperature": 0.0,
                    "stopSequences": ["\n", ".", ","],
                },
            },
            timeout=30,
        )
        if r.status_code == 429:
            time.sleep(4)    # Gemini free: 15 RPM
            return None
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        return text.strip().lower()
    except Exception as e:
        log.debug(f"Gemini error: {e}")
        return None


def call_openrouter(prompt: str, model: str) -> str | None:
    """Calls OpenRouter API (free models)."""
    try:
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/social-rag",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 5,
                "temperature": 0.0,
            },
            timeout=60,
        )
        if r.status_code == 429:
            time.sleep(3)
            return None
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip().lower()
    except Exception as e:
        log.debug(f"OpenRouter error: {e}")
        return None


# ─── LABEL ONE DOCUMENT ───────────────────────────────────────────────────────

def label_document(
    text: str,
    event_type: str,
    date: str,
    backend: dict,
    max_retries: int = 3,
) -> str | None:
    """
    Labels one document. Tries up to max_retries times.
    Returns the raw label string (e.g. 'hawkish', 'hot') or None.
    """
    text_input = text[:MAX_DOC_CHARS].strip()

    if event_type == "FOMC":
        prompt = FOMC_PROMPT.format(text=text_input)
        valid  = VALID_FOMC
    else:
        prompt = MACRO_PROMPT.format(event_type=event_type, text=text_input)
        valid  = VALID_MACRO

    caller = {
        "ollama":      call_ollama,
        "groq":        call_groq,
        "gemini":      call_gemini,
        "openrouter":  call_openrouter,
    }[backend["name"]]

    for attempt in range(1, max_retries + 1):
        raw = caller(prompt, backend["model"])
        if raw is None:
            time.sleep(0.5 * attempt)
            continue

        # Normalise — strip punctuation, take first word
        clean = re.sub(r"[^a-z]", " ", raw).strip().split()[0] if raw else ""

        if clean in valid:
            return clean

        # Fuzzy match for common model verbosity
        # e.g. "the tone is hawkish" → "hawkish"
        for v in valid:
            if v in raw:
                return v

        log.debug(f"Unexpected output '{raw}' for {date} {event_type} "
                  f"(attempt {attempt})")

    log.warning(f"Failed to label {date} {event_type} after {max_retries} attempts")
    return None


# ─── DOCUMENT RECONSTRUCTION ──────────────────────────────────────────────────

def reconstruct_documents(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuilds one row per document from sentence-level data."""
    records = []
    for doc_id, group in df.groupby("doc_id"):
        group = group.sort_values("sentence_idx")
        etype = group["event_type"].iloc[0]
        # First 5 sentences for macro (summary only), all for FOMC
        if etype != "FOMC":
            group = group[group["sentence_idx"] < 5]
        full_text = " ".join(group["sentence"].tolist()).strip()
        records.append({
            "doc_id":           doc_id,
            "date":             group["date"].iloc[0],
            "event_type":       etype,
            "report_period":    group["report_period"].iloc[0],
            "split":            group["split"].iloc[0],
            "avg_return_pct":   group["avg_return_pct"].iloc[0],
            "market_direction": group["direction"].iloc[0],
            "headline_value":   group["headline_value"].iloc[0],
            "surprise":         group["surprise"].iloc[0],
            "confound_flag":    group["confound_flag"].iloc[0],
            "full_text":        full_text,
        })
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


# ─── RATE LIMIT DELAYS ────────────────────────────────────────────────────────

BACKEND_DELAYS = {
    "ollama":     0.0,    # local — no delay needed
    "groq":       0.12,   # 8 req/sec safe (limit is ~14k/day, 500k tokens/min)
    "gemini":     4.1,    # 15 RPM free tier = 1 req/4 seconds
    "openrouter": 1.0,    # conservative for free tier
}


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("Free Tone Labeler — Financial Document Annotation")
    log.info("=" * 60)

    # ── Detect backend ────────────────────────────────────────────────────────
    backend = detect_backend()
    delay   = BACKEND_DELAYS[backend["name"]]
    log.info(f"Backend: {backend['name']} / {backend['model']}")
    log.info(f"Delay between requests: {delay}s")

    # ── Load data ─────────────────────────────────────────────────────────────
    log.info(f"\nLoading {INPUT_FILE}...")
    df_sent = pd.read_csv(INPUT_FILE)
    log.info(f"  Loaded {len(df_sent)} sentences")

    df_docs = reconstruct_documents(df_sent)
    log.info(f"  Reconstructed {len(df_docs)} documents")
    log.info(f"  Types: {df_docs['event_type'].value_counts().to_dict()}")

    # ── Resume checkpoint ─────────────────────────────────────────────────────
    ckpt_file  = "tone_checkpoint.json"
    completed: dict[int, str] = {}

    if Path(ckpt_file).exists():
        with open(ckpt_file) as f:
            completed = {int(k): v for k, v in json.load(f).items()}
        log.info(f"  Resuming from checkpoint: {len(completed)} already done")

    # ── Estimate runtime ──────────────────────────────────────────────────────
    to_label = df_docs[~df_docs["doc_id"].isin(completed)]
    n_todo   = len(to_label)
    est_secs = n_todo * max(delay, 0.5) if backend["name"] != "ollama" else n_todo * 3
    log.info(f"\nLabeling {n_todo} documents...")
    log.info(f"Estimated time: ~{est_secs/60:.1f} minutes\n")

    # ── Label loop ────────────────────────────────────────────────────────────
    for i, (_, row) in enumerate(to_label.iterrows()):
        t0    = time.time()
        label = label_document(
            text       = row["full_text"],
            event_type = row["event_type"],
            date       = row["date"],
            backend    = backend,
        )

        if label:
            completed[int(row["doc_id"])] = label
            log.info(
                f"  [{i+1:3d}/{n_todo}] {row['date']}  {row['event_type']:4s}  "
                f"{label:8s}  return={row['avg_return_pct']:+.2f}%"
            )

        # Checkpoint every 20 docs
        if (i + 1) % 20 == 0:
            with open(ckpt_file, "w") as f:
                json.dump({str(k): v for k, v in completed.items()}, f)
            log.info(f"  [checkpoint {len(completed)}/{len(df_docs)}]")

        # Rate limiting
        elapsed = time.time() - t0
        if delay > elapsed:
            time.sleep(delay - elapsed)

    # Final checkpoint
    with open(ckpt_file, "w") as f:
        json.dump({str(k): v for k, v in completed.items()}, f)

    # ── Build labeled doc dataframe ───────────────────────────────────────────
    df_docs["tone"]         = df_docs["doc_id"].map(completed)
    df_docs["tone_unified"] = df_docs["tone"].map(UNIFIED_MAP)

    failed = df_docs["tone"].isnull().sum()
    if failed:
        log.warning(f"  {failed} documents could not be labeled")

    # ── Distribution and sanity check ─────────────────────────────────────────
    log.info("\n=== LABEL DISTRIBUTION ===")
    for etype in ["FOMC", "CPI", "NFP"]:
        sub = df_docs[df_docs["event_type"] == etype]
        log.info(f"  {etype}: {sub['tone'].value_counts().to_dict()}")

    log.info("\n=== UNIFIED LABELS ===")
    log.info(f"  {df_docs['tone_unified'].value_counts().to_dict()}")

    log.info("\n=== SANITY CHECK — tone vs avg return ===")
    log.info("  (tightening should have different mean return from easing)")
    for tone in ["tightening", "easing", "neutral"]:
        sub = df_docs[df_docs["tone_unified"] == tone]["avg_return_pct"].dropna()
        if len(sub):
            log.info(f"  {tone:12s}: mean={sub.mean():+.3f}%  n={len(sub)}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    df_docs.to_csv(DOC_OUTPUT, index=False)
    log.info(f"\nSaved → {DOC_OUTPUT}")

    # Merge tone into sentence-level dataset
    tone_map    = df_docs.set_index("doc_id")["tone"]
    unified_map = df_docs.set_index("doc_id")["tone_unified"]

    df_sent["tone"]         = df_sent["doc_id"].map(tone_map)
    df_sent["tone_unified"] = df_sent["doc_id"].map(unified_map)
    df_sent = df_sent.dropna(subset=["tone"])

    col_order = [
        "doc_id", "sentence_idx", "split",
        "sentence", "sentence_len",
        "date", "event_type", "report_period",
        "tone", "tone_unified",
        "direction", "avg_return_pct",
        "headline_value", "surprise",
        "is_emergency", "confound_flag", "data_resolution",
    ]
    df_sent = df_sent[[c for c in col_order if c in df_sent.columns]]
    df_sent.to_csv(SENT_OUTPUT, index=False)
    log.info(f"Saved → {SENT_OUTPUT}  ({len(df_sent)} sentences)")

    log.info("\n" + "=" * 60)
    log.info("DONE")
    log.info("=" * 60)
    log.info("Next: run finbert_finetune_v3.py using training_dataset_tone.csv")
    log.info("  Label column: tone_unified  (tightening / easing / neutral)")
    log.info("=" * 60)


if __name__ == "__main__":
    main()