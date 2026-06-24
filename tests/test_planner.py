import json
from app.agent.planner import make_plan, build_manifest, PlanResult
from app.ingestion.artifact import InputArtifact
from app.tools.all_tools import registry
from tests.fakes import FakeLLMClient, result


def _arts():
    a = InputArtifact(id="p1", kind="pdf", filename="notes.pdf", raw_text="Action items: X")
    return {"p1": a}


def test_make_plan_returns_steps():
    payload = {
        "needs_clarification": False,
        "clarifying_question": None,
        "plan": [
            {"tool": "get_artifact_text", "why": "read pdf"},
            {"tool": "answer", "why": "return action items"},
        ],
    }
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    pr = make_plan(llm, registry, "What are the action items?", _arts(), "gpt-4o")
    assert isinstance(pr, PlanResult)
    assert pr.needs_clarification is False
    assert pr.plan[0]["tool"] == "get_artifact_text"


def test_make_plan_clarifies():
    payload = {
        "needs_clarification": True,
        "clarifying_question": "Summary or sentiment?",
        "plan": [],
    }
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    pr = make_plan(llm, registry, "do something", _arts(), "gpt-4o")
    assert pr.needs_clarification is True
    assert "sentiment" in pr.clarifying_question


def test_build_manifest_lists_artifacts():
    m = build_manifest(_arts())
    assert "p1" in m and "pdf" in m and "notes.pdf" in m
