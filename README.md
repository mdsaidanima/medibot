# MediBot - Medical Chatbot (End-to-End) [NLP]

An end-to-end medical chatbot in Python that gives preliminary health guidance from text conversations.

## Pipeline
1. **Preprocessing** (`medbot/nlp.py`) - lower-casing, contraction expansion, regex **tokenization**, stop-word removal, stemming.
2. **Intent recognition** (ML) - TF-IDF (uni+bi-grams) + Logistic Regression over 23 health intents; low-confidence → fallback.
3. **Rule-based layers** (`medbot/engine.py`)
   - Emergency detection (chest pain, stroke, poisoning...) → immediately advises 108/112.
   - Symptom extraction + conversation memory → possible-condition suggestions.
4. **Response generation** - treatment/self-care advice, red-flag warnings, medical disclaimer.
5. **Interfaces** - Streamlit web app (`app.py`) and terminal chat (`cli.py`).

## Run
```bash
pip install -r requirements.txt
python train.py        # trains & saves model.joblib
streamlit run app.py   # web UI
python cli.py          # terminal UI
```

## Knowledge base
`data/intents.json` -> `knowledge` holds condition explainers (asthma, TB, IBS, anxiety, depression, dengue...). Each entry has `aliases`; matching is typo-tolerant ("astama" -> asthma). Add an entry to cover a new topic - no retraining needed.

## Test
```bash
python tests/test_transcript.py
```
`model.joblib` is (re)built automatically when missing, stale, or saved by a different scikit-learn version.

## Extend
Add intents/patterns in `data/intents.json`, then re-run `python train.py`. More patterns per intent = better accuracy.

> Disclaimer: educational project; provides general information only, not a diagnosis.
