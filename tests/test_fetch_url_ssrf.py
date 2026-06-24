"""Tests for SSRF guard in fetch_url."""

from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import MagicMock


from app.tools.fetch import fetch_url

_BLOCKED_ERROR = "Blocked: URL resolves to a non-public or disallowed address."


def _fake_ctx():
    return SimpleNamespace(artifacts={}, conversation_id="test")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _addrinfo(ip: str):
    """Return a minimal getaddrinfo result list for a single IP."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))]


# ---------------------------------------------------------------------------
# Blocked cases
# ---------------------------------------------------------------------------


def test_ssrf_link_local_metadata_blocked(monkeypatch):
    """http://169.254.169.254 must be blocked before any httpx call."""
    monkeypatch.setattr(
        "httpx.get",
        MagicMock(side_effect=AssertionError("httpx.get must not be called")),
    )
    result = fetch_url(_fake_ctx(), "http://169.254.169.254/latest/meta-data/")
    assert result["error"] == _BLOCKED_ERROR
    assert result["text"] == ""


def test_ssrf_loopback_blocked(monkeypatch):
    """http://127.0.0.1:8000/ must be blocked."""
    monkeypatch.setattr(
        "httpx.get",
        MagicMock(side_effect=AssertionError("httpx.get must not be called")),
    )
    result = fetch_url(_fake_ctx(), "http://127.0.0.1:8000/")
    assert result["error"] == _BLOCKED_ERROR


def test_ssrf_file_scheme_blocked(monkeypatch):
    """Non-http/https schemes like file:// must be blocked."""
    monkeypatch.setattr(
        "httpx.get",
        MagicMock(side_effect=AssertionError("httpx.get must not be called")),
    )
    result = fetch_url(_fake_ctx(), "file:///etc/passwd")
    assert result["error"] == _BLOCKED_ERROR


# ---------------------------------------------------------------------------
# Allowed case
# ---------------------------------------------------------------------------


def test_public_host_proceeds(monkeypatch):
    """A public host should pass the guard and reach the request layer."""
    # Patch getaddrinfo to return a public IP (no DNS hit)
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda *_a, **_kw: _addrinfo("93.184.216.34"),
    )

    fake_response = MagicMock()
    fake_response.text = "<html><body><p>hello world content</p></body></html>"
    fake_response.raise_for_status = MagicMock()

    monkeypatch.setattr("httpx.get", MagicMock(return_value=fake_response))

    result = fetch_url(_fake_ctx(), "http://example.com/")
    assert result.get("text"), "Expected non-empty text for a public host"
    assert "error" not in result
