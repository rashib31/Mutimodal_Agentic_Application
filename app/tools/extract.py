from __future__ import annotations
import fitz  # PyMuPDF

from app.tools.registry import registry, tool

_ID_PARAM = {
    "type": "object",
    "properties": {"artifact_id": {"type": "string", "description": "ID of the input artifact"}},
    "required": ["artifact_id"],
}


def _art(ctx, artifact_id):
    return ctx.artifacts[artifact_id]


@tool(
    registry,
    name="parse_pdf",
    description="Extract text from a PDF artifact; OCR pages that lack a text layer.",
    parameters=_ID_PARAM,
    cost_weight=1.0,
)
def parse_pdf(ctx, artifact_id):
    art = _art(ctx, artifact_id)
    doc = fitz.open(stream=art.metadata["bytes"], filetype="pdf")
    parts, ocr_pages = [], 0
    for page in doc:
        txt = page.get_text().strip()
        if len(txt) < 10:  # near-empty → scanned page, OCR via vision
            pix = page.get_pixmap(dpi=150)
            img = pix.tobytes("png")
            res = ctx.llm.vision("Transcribe all text in this page verbatim.", img, "image/png")
            txt = res.text.strip()
            ocr_pages += 1
        parts.append(txt)
    page_count = doc.page_count
    doc.close()
    text = "\n\n".join(parts).strip()
    confidence = 0.6 if ocr_pages else 0.97
    return {
        "text": text,
        "page_count": page_count,
        "ocr_pages": ocr_pages,
        "confidence": confidence,
    }


@tool(
    registry,
    name="ocr_image",
    description="OCR an image artifact, returning a cleaned transcript and confidence.",
    parameters=_ID_PARAM,
    cost_weight=1.0,
)
def ocr_image(ctx, artifact_id):
    art = _art(ctx, artifact_id)
    mime = art.metadata.get("content_type") or "image/png"
    prompt = (
        "Transcribe ALL text in this image verbatim, preserving code formatting and "
        "line breaks. Return only the transcribed text."
    )
    res = ctx.llm.vision(prompt, art.metadata["bytes"], mime)
    text = res.text.strip()
    confidence = 0.9 if text else 0.0
    return {"text": text, "confidence": confidence}


@tool(
    registry,
    name="transcribe_audio",
    description="Transcribe an audio artifact to text and report its duration in seconds.",
    parameters=_ID_PARAM,
    cost_weight=1.0,
)
def transcribe_audio(ctx, artifact_id):
    art = _art(ctx, artifact_id)
    text, duration = ctx.llm.transcribe(art.metadata["bytes"], art.filename)
    return {"text": text.strip(), "duration_seconds": duration}


@tool(
    registry,
    name="get_artifact_text",
    description="Return the full extracted text of an artifact by id.",
    parameters=_ID_PARAM,
    cost_weight=0.0,
)
def get_artifact_text(ctx, artifact_id):
    return {"text": _art(ctx, artifact_id).raw_text}
