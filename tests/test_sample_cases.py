import json
from unittest.mock import patch
import fitz
from app.ingestion.runner import ingest
from app.agent.executor import run_agent
from app.tools.all_tools import registry
from app.config import Settings
from tests.fakes import FakeLLMClient, result


def _settings():
    return Settings(openai_api_key="x", max_iterations=8)


def _pdf(text):
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


SUMMARY_JSON = json.dumps(
    {"one_line": "A talk.", "bullets": ["a", "b", "c"], "five_sentence": "S1. S2. S3. S4. S5."}
)


def test_case1_audio_transcribe_and_summary():
    plan = result(
        text=json.dumps(
            {
                "needs_clarification": False,
                "clarifying_question": None,
                "plan": [
                    {"tool": "transcribe_audio", "why": "stt"},
                    {"tool": "summarize", "why": "summarize"},
                    {"tool": "answer", "why": "respond"},
                ],
            }
        )
    )
    t_call = result(
        tool_calls=[{"id": "1", "name": "transcribe_audio", "arguments": {"artifact_id": None}}]
    )
    s_call = result(
        tool_calls=[{"id": "2", "name": "summarize", "arguments": {"text": "lecture text"}}]
    )
    a_call = result(
        tool_calls=[{"id": "3", "name": "answer", "arguments": {"text": "Summary + duration 300s"}}]
    )
    llm = FakeLLMClient(
        responses=[plan, t_call, s_call, a_call], transcript=("lecture text", 300.0)
    )
    files = [("lecture.mp3", "audio/mpeg", b"ID3audiodata")]
    arts = ingest(files, "Summarize this lecture", llm, registry, _settings())
    # fix artifact id in scripted call now that we know it
    aid = [a.id for a in arts.values() if a.kind == "audio"][0]
    t_call.tool_calls[0].arguments["artifact_id"] = aid
    out = run_agent(llm, registry, "Summarize this lecture", arts, _settings())
    assert out["type"] == "final"
    audio = [a for a in arts.values() if a.kind == "audio"][0]
    assert audio.metadata["duration_seconds"] == 300.0


def test_case2_pdf_action_items():
    plan = result(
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
    g_call = result(
        tool_calls=[{"id": "1", "name": "get_artifact_text", "arguments": {"artifact_id": "X"}}]
    )
    a_call = result(
        tool_calls=[
            {"id": "2", "name": "answer", "arguments": {"text": "Action items: 1) ship 2) email"}}
        ]
    )
    llm = FakeLLMClient(responses=[plan, g_call, a_call])
    files = [
        ("notes.pdf", "application/pdf", _pdf("Notes. Action items: ship build; email client."))
    ]
    arts = ingest(files, "What are the action items?", llm, registry, _settings())
    g_call.tool_calls[0].arguments["artifact_id"] = [
        a.id for a in arts.values() if a.kind == "pdf"
    ][0]
    out = run_agent(llm, registry, "What are the action items?", arts, _settings())
    assert "Action items" in out["text"]


def test_case3_image_code_explain():
    plan = result(
        text=json.dumps(
            {
                "needs_clarification": False,
                "clarifying_question": None,
                "plan": [
                    {"tool": "explain_code", "why": "explain"},
                    {"tool": "answer", "why": "respond"},
                ],
            }
        )
    )
    e_call = result(
        tool_calls=[
            {
                "id": "1",
                "name": "explain_code",
                "arguments": {"code": "for i in range(n): print(i)"},
            }
        ]
    )
    a_call = result(
        tool_calls=[
            {"id": "2", "name": "answer", "arguments": {"text": "Python loop, O(n), no bugs."}}
        ]
    )
    explain_json = json.dumps(
        {"language": "python", "explanation": "loop", "bugs": [], "time_complexity": "O(n)"}
    )
    llm = FakeLLMClient(
        responses=[
            result(text="for i in range(n): print(i)"),  # ocr (vision)
            plan,
            e_call,
            result(text=explain_json),
            a_call,
        ]
    )
    files = [("code.png", "image/png", b"\x89PNG\r\nfakeimg")]
    arts = ingest(files, "Explain", llm, registry, _settings())
    out = run_agent(llm, registry, "Explain", arts, _settings())
    assert "O(n)" in out["text"]


def test_case4_pdf_youtube_chain():
    plan = result(
        text=json.dumps(
            {
                "needs_clarification": False,
                "clarifying_question": None,
                "plan": [
                    {"tool": "get_artifact_text", "why": "read pdf"},
                    {"tool": "fetch_youtube_transcript", "why": "get transcript"},
                    {"tool": "summarize", "why": "summarize"},
                    {"tool": "answer", "why": "respond"},
                ],
            }
        )
    )
    g = result(
        tool_calls=[{"id": "1", "name": "get_artifact_text", "arguments": {"artifact_id": "X"}}]
    )
    y = result(
        tool_calls=[
            {
                "id": "2",
                "name": "fetch_youtube_transcript",
                "arguments": {"url": "https://youtu.be/dQw4w9WgXcQ"},
            }
        ]
    )
    s = result(
        tool_calls=[{"id": "3", "name": "summarize", "arguments": {"text": "video transcript"}}]
    )
    a = result(
        tool_calls=[
            {"id": "4", "name": "answer", "arguments": {"text": "1-line + bullets + 5 sentences"}}
        ]
    )
    llm = FakeLLMClient(responses=[plan, g, y, s, result(text=SUMMARY_JSON), a])
    files = [("ref.pdf", "application/pdf", _pdf("See https://youtu.be/dQw4w9WgXcQ for the talk."))]
    arts = ingest(files, "Hit the YT URL in this PDF and summarize it", llm, registry, _settings())
    g.tool_calls[0].arguments["artifact_id"] = [a.id for a in arts.values() if a.kind == "pdf"][0]
    with patch(
        "app.tools.fetch.YouTubeTranscriptApi.get_transcript",
        return_value=[{"text": "video transcript about solar"}],
    ):
        out = run_agent(
            llm, registry, "Hit the YT URL in this PDF and summarize it", arts, _settings()
        )
    assert out["type"] == "final"
    tools_used = [e["tool"] for e in out["trace"] if e["type"] == "tool_call"]
    assert "fetch_youtube_transcript" in tools_used
    assert "1-line" in out["text"]


def test_case5_audio_pdf_same_topic():
    plan = result(
        text=json.dumps(
            {
                "needs_clarification": False,
                "clarifying_question": None,
                "plan": [
                    {"tool": "transcribe_audio", "why": "stt"},
                    {"tool": "get_artifact_text", "why": "pdf"},
                    {"tool": "answer", "why": "compare"},
                ],
            }
        )
    )
    t = result(
        tool_calls=[{"id": "1", "name": "transcribe_audio", "arguments": {"artifact_id": "A"}}]
    )
    g = result(
        tool_calls=[{"id": "2", "name": "get_artifact_text", "arguments": {"artifact_id": "P"}}]
    )
    a = result(
        tool_calls=[
            {"id": "3", "name": "answer", "arguments": {"text": "Yes, both discuss solar energy."}}
        ]
    )
    llm = FakeLLMClient(responses=[plan, t, g, a], transcript=("solar energy talk", 120.0))
    files = [
        ("talk.mp3", "audio/mpeg", b"ID3"),
        ("doc.pdf", "application/pdf", _pdf("Solar energy report")),
    ]
    arts = ingest(
        files, "Do the audio and document discuss the same topic?", llm, registry, _settings()
    )
    aid = [a2.id for a2 in arts.values() if a2.kind == "audio"][0]
    pid = [a2.id for a2 in arts.values() if a2.kind == "pdf"][0]
    t.tool_calls[0].arguments["artifact_id"] = aid
    g.tool_calls[0].arguments["artifact_id"] = pid
    out = run_agent(
        llm, registry, "Do the audio and document discuss the same topic?", arts, _settings()
    )
    assert "same topic" in out["text"] or "solar" in out["text"].lower()
