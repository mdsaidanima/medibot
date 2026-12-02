"""Lightweight NLP pipeline: normalisation, tokenization, stop-word removal, stemming.
Pure Python (no NLTK corpus downloads) so it works offline."""
import re

# Keep negations and medical-relevant words; drop only filler words.
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "i", "me", "my", "mine",
    "we", "you", "your", "it", "its", "of", "to", "in", "on", "at", "for", "with", "and", "or",
    "so", "very", "really", "just", "please", "some", "any", "do", "does", "did", "that", "this",
    "have", "has", "had", "getting", "get", "since", "from", "about", "feel", "feeling", "think",
}

CONTRACTIONS = {"can't": "cannot", "won't": "will not", "don't": "do not", "i'm": "i am",
                "i've": "i have", "it's": "it is", "isn't": "is not", "didn't": "did not"}

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)   # "hiii" -> "hi", "hellooo" -> "hello"
    for k, v in CONTRACTIONS.items():
        text = text.replace(k, v)
    return text

def tokenize(text: str):
    """Word tokenization using a regex."""
    return re.findall(r"[a-z]+", normalize(text))

def stem(word: str) -> str:
    """Very small suffix-stripping stemmer."""
    for suf in ("ingly", "ness", "ing", "ies", "ed", "es", "ly", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)] + ("y" if suf == "ies" else "")
    return word

def preprocess(text: str) -> str:
    tokens = [stem(t) for t in tokenize(text) if t not in STOPWORDS]
    return " ".join(tokens)
