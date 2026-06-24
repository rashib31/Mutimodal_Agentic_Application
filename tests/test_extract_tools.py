import fitz  # PyMuPDF
from app.tools.extract import registry as ex_registry
from app.tools.base import ToolContext
from app.ingestion.artifact import InputArtifact
from tests.fakes import FakeLLMClient, result


def _pdf_bytes(text="Action items: ship it"):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _ctx(art, llm=None):
    return ToolContext(artifacts={art.id: art}, llm=llm or FakeLLMClient(), emit=lambda e: None)


def test_parse_pdf_text_layer():
    art = InputArtifact(id="p1", kind="pdf", filename="m.pdf")
    art.metadata["bytes"] = _pdf_bytes()
    out = ex_registry.run("parse_pdf", {"artifact_id": "p1"}, _ctx(art))
    assert "Action items" in out["text"]
    assert out["page_count"] == 1
    assert out["ocr_pages"] == 0


def test_ocr_image_uses_vision():
    art = InputArtifact(id="i1", kind="image", filename="c.png")
    art.metadata["bytes"] = b"\x89PNG\r\n"
    llm = FakeLLMClient(responses=[result(text="def f(): pass")])
    out = ex_registry.run("ocr_image", {"artifact_id": "i1"}, _ctx(art, llm))
    assert "def f" in out["text"]
    assert 0.0 <= out["confidence"] <= 1.0


def test_transcribe_audio():
    art = InputArtifact(id="a1", kind="audio", filename="r.mp3")
    art.metadata["bytes"] = b"ID3audio"
    llm = FakeLLMClient(transcript=("hello world lecture", 300.0))
    out = ex_registry.run("transcribe_audio", {"artifact_id": "a1"}, _ctx(art, llm))
    assert out["text"] == "hello world lecture"
    assert out["duration_seconds"] == 300.0


def test_get_artifact_text():
    art = InputArtifact(id="t1", kind="text", filename="q.txt", raw_text="full body")
    out = ex_registry.run("get_artifact_text", {"artifact_id": "t1"}, _ctx(art))
    assert out["text"] == "full body"
