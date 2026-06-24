from __future__ import annotations

_EXT = {
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
    "webp": "image",
    "gif": "image",
    "pdf": "pdf",
    "mp3": "audio",
    "wav": "audio",
    "m4a": "audio",
    "ogg": "audio",
    "flac": "audio",
    "txt": "text",
    "md": "text",
}

_MIME = {"image": "image/", "pdf": "application/pdf", "audio": "audio/", "text": "text/"}


def detect_kind(filename: str, content_type: str | None) -> str:
    if content_type:
        if content_type.startswith("image/"):
            return "image"
        if content_type == "application/pdf":
            return "pdf"
        if content_type.startswith("audio/"):
            return "audio"
        if content_type.startswith("text/"):
            return "text"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _EXT.get(ext, "unknown")
