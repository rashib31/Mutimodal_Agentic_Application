import json
from app.agent.executor import run_agent
from app.ingestion.artifact import InputArtifact
from app.tools.all_tools import registry
from app.config import Settings
from tests.fakes import FakeLLMClient, result


def _settings():
    return Settings(openai_api_key="x", max_iterations=5)


def _pdf_artifact():
    a = InputArtifact(
        id="p1",
        kind="pdf",
        filename="notes.pdf",
        raw_text="Action items: ship the build; email the client",
    )
    return {"p1": a}


def test_executor_runs_plan_to_final():
    plan_resp = result(
        text=json.dumps(
            {
                "needs_clarification": False,
                "clarifying_question": None,
                "plan": [
                    {"tool": "get_artifact_text", "why": "read"},
                    {"tool": "answer", "why": "respond"},
                ],
            }
        )
    )
    # turn 1: call get_artifact_text; turn 2: answer
    turn1 = result(
        tool_calls=[{"id": "c1", "name": "get_artifact_text", "arguments": {"artifact_id": "p1"}}]
    )
    turn2 = result(
        tool_calls=[
            {
                "id": "c2",
                "name": "answer",
                "arguments": {"text": "Action items: ship build; email client"},
            }
        ]
    )
    llm = FakeLLMClient(responses=[plan_resp, turn1, turn2])
    out = run_agent(llm, registry, "What are the action items?", _pdf_artifact(), _settings())
    assert out["type"] == "final"
    assert "ship build" in out["text"]
    assert any(e["type"] == "tool_result" for e in out["trace"])


def test_executor_returns_clarification():
    plan_resp = result(
        text=json.dumps(
            {
                "needs_clarification": True,
                "clarifying_question": "Summary or sentiment?",
                "plan": [],
            }
        )
    )
    llm = FakeLLMClient(responses=[plan_resp])
    out = run_agent(llm, registry, "do it", _pdf_artifact(), _settings())
    assert out["type"] == "clarification"
    assert "sentiment" in out["question"]


def test_executor_handles_tool_error_and_continues():
    plan_resp = result(
        text=json.dumps({"needs_clarification": False, "clarifying_question": None, "plan": []})
    )
    # ask for parse_pdf on a missing artifact id → KeyError inside tool
    turn1 = result(
        tool_calls=[{"id": "c1", "name": "parse_pdf", "arguments": {"artifact_id": "MISSING"}}]
    )
    turn2 = result(
        tool_calls=[
            {"id": "c2", "name": "answer", "arguments": {"text": "Could not read the PDF."}}
        ]
    )
    llm = FakeLLMClient(responses=[plan_resp, turn1, turn2])
    out = run_agent(llm, registry, "read pdf", _pdf_artifact(), _settings())
    assert out["type"] == "final"
    assert any(e["type"] == "error" for e in out["trace"])
