import json
from fastapi.testclient import TestClient
from app.main import app
from app.api.chat import get_llm
from tests.fakes import FakeLLMClient, result


def _script():
    plan = result(
        text=json.dumps(
            {
                "needs_clarification": False,
                "clarifying_question": None,
                "plan": [{"tool": "answer", "why": "respond"}],
            }
        )
    )
    answer = result(
        tool_calls=[{"id": "c1", "name": "answer", "arguments": {"text": "Hello there!"}}]
    )
    return FakeLLMClient(responses=[plan, answer])


def test_chat_endpoint_streams_final():
    app.dependency_overrides[get_llm] = lambda: _script()
    client = TestClient(app)
    resp = client.post("/api/chat", data={"text": "hi"})
    assert resp.status_code == 200
    body = resp.text
    assert '"event": "final"' in body or '"event":"final"' in body
    assert "Hello there!" in body
    assert '"event": "done"' in body or '"event":"done"' in body
    app.dependency_overrides.clear()
