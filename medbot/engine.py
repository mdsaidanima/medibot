"""ChatEngine: hybrid ML (intent classifier) + rule-based (emergency, symptom checker)."""
import difflib
import json
import random
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from .nlp import preprocess, normalize, tokenize, stem

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "intents.json"
MODEL_PATH = ROOT / "model.joblib"

DISCLAIMER = ("\n\n_⚕️ This is general information, not a medical diagnosis. "
              "Please consult a qualified doctor for proper care._")
FALLBACK = ("I'm not sure I understood that. Could you describe your symptoms in a bit more detail? "
            "For example: *'I have fever and headache since 2 days'*.")
UNKNOWN_TOPIC = ("I don't have information on that topic yet. I can explain conditions like asthma, diabetes, "
                 "high blood pressure, TB, dengue, malaria, typhoid, anxiety, depression, IBS and more - "
                 "or describe your symptoms (e.g. *'I have cough and fever since 3 days'*).")
INFO_PREFIX = re.compile(r"^\s*(what\s+is|what\s+are|what's|whats|tell\s+me\s+about|explain|define|"
                         r"info(rmation)?\s+(on|about)|about|meaning\s+of|symptoms\s+of|causes\s+of|"
                         r"treatment\s+(for|of))\b", re.I)
DURATION = re.compile(r"(\d+)\s*(day|week|month)s?", re.I)
PERSONAL = re.compile(r"\b(my|me|i|im|he|she|his|her|mother|father|mom|dad|someone|friend|child|baby)\b", re.I)
DAYS = {"day": 1, "week": 7, "month": 30}
SKIP_DISCLAIMER = {"greeting", "goodbye", "thanks", "bot_identity"}


def load_data(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def train(data=None, save=True) -> Pipeline:
    """Train TF-IDF (1-2 grams) + Logistic Regression intent classifier."""
    data = data or load_data()
    X, y = [], []
    for intent in data["intents"]:
        for p in intent["patterns"]:
            X.append(preprocess(p))
            y.append(intent["tag"])
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10.0),
    )
    model.fit(X, y)
    if save:
        joblib.dump(model, MODEL_PATH)
    return model


class ChatEngine:
    def __init__(self, threshold: float = 0.30):
        self.data = load_data()
        self.responses = {i["tag"]: i["responses"] for i in self.data["intents"]}
        self.threshold = threshold
        stale = (not MODEL_PATH.exists()) or MODEL_PATH.stat().st_mtime < DATA_PATH.stat().st_mtime
        try:
            self.model = train(self.data) if stale else joblib.load(MODEL_PATH)
        except Exception:                      # e.g. model saved by another scikit-learn version
            self.model = train(self.data)
        self.knowledge = self._prepare_knowledge()
        self.symptoms_seen: set[str] = set()   # conversation memory for symptom checker

    # ---- knowledge base (typo-tolerant condition lookup) ---------------------
    def _prepare_knowledge(self):
        prepared = []
        for entry in self.data.get("knowledge", []):
            for alias in entry["aliases"]:
                prepared.append((entry, [stem(t) for t in tokenize(alias)]))
        prepared.sort(key=lambda x: -len(x[1]))          # prefer longer phrases
        return prepared

    @staticmethod
    def _tok_match(a: str, b: str) -> bool:
        if a == b:
            return True
        # fuzzy match only for longer words, so short ones like 'tb'/'ibs' must be exact
        return len(a) >= 5 and len(b) >= 5 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8

    def find_topic(self, text: str):
        """Return (entry, matched_token_count) for the best condition mentioned in text, else (None, 0)."""
        toks = [stem(t) for t in tokenize(text)]
        for entry, alias in self.knowledge:
            k = len(alias)
            for i in range(len(toks) - k + 1):
                if all(self._tok_match(toks[i + j], alias[j]) for j in range(k)):
                    return entry, k
        return None, 0

    @staticmethod
    def is_informational(text: str, topic_len: int = 0) -> bool:
        if INFO_PREFIX.match(text):
            return True
        n = len(tokenize(text))
        return topic_len > 0 and n <= topic_len + 1       # bare term, e.g. "tuberculosis"

    @staticmethod
    def duration_days(text: str) -> int:
        days = 0
        for n, unit in DURATION.findall(text):
            days = max(days, int(n) * DAYS[unit.lower()])
        return days

    # ---- rule-based parts -------------------------------------------------
    def emergency_hits(self, text: str) -> set:
        t = normalize(text)
        return {k for k in self.data["emergency"]["keywords"] if k in t}

    def is_emergency(self, text: str) -> bool:
        return bool(self.emergency_hits(text))

    def extract_symptoms(self, text: str) -> set:
        t = normalize(text)
        found = set()
        for name, kws in self.data["symptoms"].items():
            if any(k in t for k in kws):
                found.add(name)
        return found

    def possible_conditions(self, symptoms: set, top_n=3):
        scored = []
        for cond, info in self.data["conditions"].items():
            overlap = symptoms & set(info["symptoms"])
            if len(overlap) >= 2:
                scored.append((len(overlap) / len(info["symptoms"]), cond, info["advice"], overlap))
        scored.sort(reverse=True)
        return scored[:top_n]

    # ---- ML part ----------------------------------------------------------
    def predict_intent(self, text: str):
        clean = preprocess(text)
        if not clean:
            return None, 0.0
        probs = self.model.predict_proba([clean])[0]
        idx = probs.argmax()
        return self.model.classes_[idx], float(probs[idx])

    # ---- main entry -------------------------------------------------------
    def reply(self, text: str) -> dict:
        if not text.strip():
            return {"text": "Please type something.", "intent": None, "confidence": 0.0, "emergency": False}

        topic, topic_len = self.find_topic(text)
        informational = self.is_informational(text, topic_len)
        hits = self.emergency_hits(text)

        # Emergency first - unless the person is only *asking about* a condition whose name
        # is the trigger word (e.g. "what is stroke"); that topic's answer itself leads with 108/112.
        if hits and not (informational and not PERSONAL.search(normalize(text)) and topic and hits <= set(topic.get("covers_emergency", []))):
            return {"text": self.data["emergency"]["response"], "intent": "emergency",
                    "confidence": 1.0, "emergency": True}

        # Known condition mentioned (typos tolerated) -> knowledge answer
        if topic:
            out = topic["response"]
            days = 0 if informational else self.duration_days(text)
            if days >= 14 and not topic.get("urgent"):
                out += ("\n\nYou mentioned this has lasted about "
                        f"{days // 7} week(s). That's long enough that I'd recommend seeing a doctor "
                        "rather than relying on general tips.")
            if not topic.get("urgent"):
                out += DISCLAIMER
            return {"text": out, "intent": f"info:{topic['name']}", "confidence": 1.0,
                    "emergency": bool(topic.get("urgent"))}

        # Questions like "what is X" are not symptom reports: don't record them as symptoms
        new_symptoms = set() if informational else self.extract_symptoms(text)
        self.symptoms_seen |= new_symptoms
        intent, conf = self.predict_intent(text)

        # Multiple symptoms mentioned -> rule-based symptom checker
        if len(self.symptoms_seen) >= 2 and new_symptoms:
            matches = self.possible_conditions(self.symptoms_seen)
            if matches:
                lines = [f"Based on your symptoms (**{', '.join(sorted(self.symptoms_seen))}**), "
                         "these are some *possibilities* (not a diagnosis):\n"]
                for score, cond, advice, overlap in matches:
                    lines.append(f"- **{cond}** - matches {', '.join(sorted(overlap))}. {advice}")
                lines.append("\nTell me more symptoms for a better guide, or type *reset* to start over.")
                return {"text": "\n".join(lines) + DISCLAIMER, "intent": "symptom_checker",
                        "confidence": conf, "emergency": False}

        # "what is <unknown>" must not be mistaken for "what is your name"
        if informational and intent == "bot_identity" and not re.search(r"\b(you|your|medibot|bot)\b", normalize(text)):
            return {"text": UNKNOWN_TOPIC, "intent": "unknown_topic", "confidence": conf, "emergency": False}

        if intent is None or conf < self.threshold:
            return {"text": FALLBACK, "intent": "fallback", "confidence": conf, "emergency": False}

        text_out = random.choice(self.responses[intent])
        if intent not in SKIP_DISCLAIMER:
            text_out += DISCLAIMER
        return {"text": text_out, "intent": intent, "confidence": conf, "emergency": False}

    def reset(self):
        self.symptoms_seen.clear()
