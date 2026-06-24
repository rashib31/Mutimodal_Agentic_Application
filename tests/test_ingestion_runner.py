import fitz
from app.ingestion.runner import ingest
from app.tools.all_tools import registry
from app.config import Settings
from tests.fakes import FakeLLMClient


def _pdf_bytes(text="Hello PDF"):
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_ingest_text_and_pdf():
    files = [("notes.pdf", "application/pdf", _pdf_bytes("Quarterly report"))]
    arts = ingest(files, "summarize this", FakeLLMClient(), registry, Settings(openai_api_key="x"))
    kinds = sorted(a.kind for a in arts.values())
    assert kinds == ["pdf", "text"]
    pdf = [a for a in arts.values() if a.kind == "pdf"][0]
    assert "Quarterly report" in pdf.raw_text
    assert pdf.status == "done"


def test_ingest_rejects_oversized():
    big = b"0" * (2 * 1024 * 1024)
    files = [("huge.mp3", "audio/mpeg", big)]
    arts = ingest(
        files, None, FakeLLMClient(), registry, Settings(openai_api_key="x", max_file_mb=1)
    )
    a = list(arts.values())[0]
    assert a.status == "error"
