from app.agent.trace import Tracer


def test_tracer_records_and_emits():
    seen = []
    t = Tracer(emit=seen.append)
    t.plan([{"tool": "parse_pdf", "why": "extract"}], {"usd": 0.01})
    t.tool_call(1, "parse_pdf", {"artifact_id": "p1"})
    t.tool_result(1, "parse_pdf", "got 3 pages", tokens=100, usd=0.001, duration=0.5)
    t.final("done")
    types = [e["type"] for e in t.events]
    assert types == ["plan", "tool_call", "tool_result", "final"]
    assert len(seen) == 4
    assert t.events[0]["estimate"]["usd"] == 0.01
