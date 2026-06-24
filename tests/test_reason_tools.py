import json
from app.tools.reason import registry as rz
from app.tools.base import ToolContext
from tests.fakes import FakeLLMClient, result


def _ctx(llm):
    return ToolContext(artifacts={}, llm=llm, emit=lambda e: None)


def test_summarize_parses_three_part():
    payload = {
        "one_line": "It ships.",
        "bullets": ["a", "b", "c"],
        "five_sentence": "S1. S2. S3. S4. S5.",
    }
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    out = rz.run("summarize", {"text": "long text"}, _ctx(llm))
    assert out["one_line"] == "It ships."
    assert len(out["bullets"]) == 3


def test_sentiment_parses():
    payload = {"label": "positive", "confidence": 0.92, "justification": "praise words"}
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    out = rz.run("analyze_sentiment", {"text": "I love it"}, _ctx(llm))
    assert out["label"] == "positive"
    assert out["confidence"] == 0.92


def test_explain_code_parses():
    payload = {
        "language": "python",
        "explanation": "loops",
        "bugs": ["off by one"],
        "time_complexity": "O(n)",
    }
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    out = rz.run("explain_code", {"code": "for i in range(n): ..."}, _ctx(llm))
    assert out["language"] == "python"
    assert out["time_complexity"] == "O(n)"
