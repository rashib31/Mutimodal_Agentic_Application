from app.ingestion.detect import detect_kind
from app.ingestion.artifact import InputArtifact


def test_detect_by_extension():
    assert detect_kind("a.png", None) == "image"
    assert detect_kind("a.jpg", None) == "image"
    assert detect_kind("doc.pdf", None) == "pdf"
    assert detect_kind("rec.mp3", None) == "audio"
    assert detect_kind("rec.m4a", None) == "audio"
    assert detect_kind("notes.txt", None) == "text"
    assert detect_kind("weird.xyz", None) == "unknown"


def test_detect_prefers_mime():
    assert detect_kind("blob", "image/png") == "image"
    assert detect_kind("blob", "application/pdf") == "pdf"
    assert detect_kind("blob", "audio/mpeg") == "audio"


def test_artifact_preview_truncates():
    a = InputArtifact(id="1", kind="text", filename="n.txt", raw_text="x" * 1000)
    assert len(a.preview(50)) <= 53  # 50 + ellipsis
