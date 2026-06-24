from __future__ import annotations
import re

_URL_RE = re.compile(r"https?://[^\s<>\"')]+")
_YT_RE = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([A-Za-z0-9_-]{11})")


def find_urls(text: str) -> list[str]:
    return list(dict.fromkeys(_URL_RE.findall(text or "")))


def find_youtube_ids(text: str) -> list[str]:
    return list(dict.fromkeys(_YT_RE.findall(text or "")))
