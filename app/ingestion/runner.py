from __future__ import annotations
import uuid

from app.ingestion.artifact import InputArtifact
from app.ingestion.detect import detect_kind
from app.tools.base import ToolContext

_KIND_TOOL = {"pdf": "parse_pdf", "image": "ocr_image", "audio": "transcribe_audio"}


def ingest(files, text, llm, registry, settings, emit=None) -> dict:
    artifacts: dict[str, InputArtifact] = {}
    emit = emit or (lambda e: None)

    if text and text.strip():
        tid = "t_" + uuid.uuid4().hex[:8]
        artifacts[tid] = InputArtifact(
            id=tid,
            kind="text",
            filename="query.txt",
            raw_text=text.strip(),
            status="done",
            extraction_confidence=1.0,
        )

    limit = settings.max_file_mb * 1024 * 1024
    for filename, content_type, data in files:
        aid = "f_" + uuid.uuid4().hex[:8]
        kind = detect_kind(filename, content_type)
        art = InputArtifact(id=aid, kind=kind, filename=filename)
        art.metadata["bytes"] = data
        art.metadata["content_type"] = content_type
        artifacts[aid] = art

        if len(data) > limit:
            art.status = "error"
            art.error = f"File exceeds {settings.max_file_mb} MB limit."
            emit({"type": "extracted", "artifact_id": aid, "status": "error", "error": art.error})
            continue

        tool_name = _KIND_TOOL.get(kind)
        if not tool_name:
            art.status = "error"
            art.error = f"Unsupported file type: {kind}"
            emit({"type": "extracted", "artifact_id": aid, "status": "error", "error": art.error})
            continue

        ctx = ToolContext(artifacts=artifacts, llm=llm, emit=emit)
        try:
            out = registry.run(tool_name, {"artifact_id": aid}, ctx)
            art.raw_text = out.get("text", "")
            art.extraction_confidence = out.get("confidence")
            art.metadata.update({k: v for k, v in out.items() if k != "text"})
            art.status = "done"
        except Exception as e:  # noqa: BLE001 - degrade gracefully
            art.status = "error"
            art.error = f"{type(e).__name__}: {e}"
        emit(
            {
                "type": "extracted",
                "artifact_id": aid,
                "kind": kind,
                "filename": filename,
                "status": art.status,
                "confidence": art.extraction_confidence,
                "preview": art.preview(500),
                "error": art.error,
            }
        )

    return artifacts
