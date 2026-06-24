from __future__ import annotations
import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx
from readability import Document
from youtube_transcript_api import YouTubeTranscriptApi

from app.tools.registry import registry, tool
from app.util.urls import find_youtube_ids


def _is_safe_public_url(url: str) -> bool:
    """Return True if the URL is safe to fetch (public, non-internal host).

    Raises nothing — callers check the return value and handle it gracefully.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = parsed.hostname
    if not hostname:
        return False
    try:
        results = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    for result in results:
        ip_str = result[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


_URL_PARAM = {
    "type": "object",
    "properties": {"url": {"type": "string", "description": "URL to fetch"}},
    "required": ["url"],
}


@tool(
    registry,
    name="fetch_youtube_transcript",
    description="Fetch the transcript of a YouTube video given its URL or watch URL.",
    parameters=_URL_PARAM,
    cost_weight=0.0,
)
def fetch_youtube_transcript(ctx, url):
    ids = find_youtube_ids(url)
    if not ids:
        return {
            "transcript": "",
            "available": False,
            "message": "No YouTube video id found in the provided URL.",
        }
    try:
        items = YouTubeTranscriptApi.get_transcript(ids[0])
        transcript = " ".join(i["text"] for i in items)
        return {"transcript": transcript, "available": True}
    except Exception as e:  # noqa: BLE001 - any fetch failure → graceful fallback
        return {
            "transcript": "",
            "available": False,
            "message": f"Transcript unavailable: {type(e).__name__}",
        }


@tool(
    registry,
    name="fetch_url",
    description="Fetch a web page and return its main readable text content and title.",
    parameters=_URL_PARAM,
    cost_weight=0.0,
)
def fetch_url(ctx, url):
    if not _is_safe_public_url(url):
        return {
            "text": "",
            "title": "",
            "error": "Blocked: URL resolves to a non-public or disallowed address.",
        }
    resp = httpx.get(
        url,
        timeout=20.0,
        follow_redirects=False,
        headers={"User-Agent": "Mozilla/5.0 (multimodal-agent)"},
    )
    resp.raise_for_status()
    doc = Document(resp.text)
    summary_html = doc.summary()
    text = re.sub(r"<[^>]+>", " ", summary_html)
    text = re.sub(r"\s+", " ", text).strip()
    return {"text": text, "title": doc.short_title()}
