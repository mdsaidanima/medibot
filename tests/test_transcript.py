"""Regression tests built from a real chat transcript. Run: python -m pytest tests -q  (or python tests/test_transcript.py)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from medbot import ChatEngine

def ask(*msgs):
    bot = ChatEngine()
    return [bot.reply(m) for m in msgs]

def test_greeting_typo():
    assert ask("hii")[0]["intent"] == "greeting"

def test_topics_answered():
    for q, key in [("what is astama", "Asthma"), ("i am having astama from 2weeks", "Asthma"),
                   ("irritable bowel syndrome (IBS)", "IBS"), ("anxiety", "Anxiety"),
                   ("depression", "Depression"), ("tuberculosis", "TB"),
                   ("Respiratory infections", "Respiratory"), ("what is viral fever", "Viral fever")]:
        r = ask(q)[0]
        assert r["intent"].startswith("info:") and key.lower() in r["text"].lower() or key in r["intent"], (q, r["intent"])

def test_duration_note():
    assert "doctor" in ask("i am having astama from 2weeks")[0]["text"].split("You mentioned")[-1]

def test_viral_fever_not_symptom_checker_after_symptoms():
    r = ask("I have fever and headache since 2 days", "what is viral fever")
    assert r[0]["intent"] == "symptom_checker"
    assert r[1]["intent"] == "info:Viral fever"

def test_stroke_info_is_urgent_but_informative():
    r = ask("Stroke")[0]
    assert r["emergency"] and "FAST" in r["text"] and "108" in r["text"]

def test_real_emergencies_still_trigger():
    for q in ["I have chest pain", "I think I am having a stroke", "my father has face drooping",
              "what is stroke, my face is drooping", "I want to kill myself"]:
        assert ask(q)[0]["intent"] == "emergency", q

def test_unknown_what_is_not_bot_identity():
    assert ask("what is zorblax")[0]["intent"] != "bot_identity"

def test_existing_behaviour_kept():
    assert ask("High blood pressure (hypertension)")[0]["intent"] == "bp_info"
    assert ask("COVID-19")[0]["intent"] == "covid_info"
    assert ask("I have fever and headache since 2 days")[0]["intent"] == "symptom_checker"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
