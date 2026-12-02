"""Train the intent classifier and report cross-validated accuracy."""
from sklearn.model_selection import cross_val_score, StratifiedKFold
from medbot.engine import train, load_data
from medbot.nlp import preprocess
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

data = load_data()
X = [preprocess(p) for i in data["intents"] for p in i["patterns"]]
y = [i["tag"] for i in data["intents"] for _ in i["patterns"]]
print(f"{len(X)} training patterns, {len(set(y))} intents")
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=2000, C=10.0))
scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=42))
print(f"3-fold CV accuracy: {scores.mean():.2%}")
train(data)
print("Model saved to model.joblib")
