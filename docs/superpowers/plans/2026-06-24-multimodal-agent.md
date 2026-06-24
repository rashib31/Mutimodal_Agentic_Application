# Multimodal Agentic Application Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and deploy a FastAPI agent that accepts text/image/PDF/audio together, extracts content, plans a minimal tool chain, executes it autonomously (asking a follow-up only when ambiguous), and streams a text-only answer plus a live plan/trace to a chat UI.

**Architecture:** FastAPI serves a static chat UI and a `/api/chat` SSE endpoint. Uploaded files become `InputArtifact`s via an ingestion pipeline that calls the same extraction tools the agent uses. A hybrid agent core (Planner → ReAct Executor that can adapt) drives a tool registry backed by OpenAI GPT‑4o (reasoning, vision OCR) and Whisper (STT). Trace events, cost estimates, and streamed tokens flow back over SSE.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, openai (>=1.40), PyMuPDF, youtube-transcript-api, httpx, readability-lxml, tenacity, pydantic-settings, pytest, ruff, black. Frontend: static HTML + vanilla JS + Tailwind CDN. Deploy: Docker → Render.

## Global Constraints

- Python 3.12; all OpenAI access through `app/llm/openai_client.py` (DI-injected, mockable) — no direct `openai` calls elsewhere.
- All final user-facing outputs are **text-only**.
- Every config value comes from `app/config.py` (pydantic-settings); env var for the key is `OPENAI_API_KEY`. Default model env `OPENAI_MODEL=gpt-4o`, transcription model env `OPENAI_TRANSCRIBE_MODEL=whisper-1`.
- Summaries everywhere use the exact 3-part format: a 1-line summary, exactly 3 bullets, and a 5-sentence summary.
- Executor hard iteration cap = 10.
- Tests use a mocked LLM client by default; real-key tests are marked `@pytest.mark.live`.
- Lint clean under `ruff check .` and `black --check .`.

---

### Task 1: Project scaffolding, config, and health check

**Files:**
- Create: `requirements.txt`, `.env.example`, `pyproject.toml`, `.gitignore`
- Create: `app/__init__.py`, `app/config.py`, `app/main.py`
- Test: `tests/__init__.py`, `tests/test_health.py`

**Interfaces:**
- Produces: `app.config.Settings` (pydantic-settings) with fields `openai_api_key: str`, `openai_model: str = "gpt-4o"`, `openai_transcribe_model: str = "whisper-1"`, `max_iterations: int = 10`, `max_file_mb: int = 25`; `get_settings() -> Settings` (cached). `app.main.app` (FastAPI) with `GET /healthz` → `{"status": "ok"}` and static mount at `/`.

- [ ] **Step 1: Write requirements.txt**

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
openai==1.51.0
pydantic-settings==2.5.2
PyMuPDF==1.24.10
youtube-transcript-api==0.6.2
httpx==0.27.2
readability-lxml==0.8.1
lxml==5.3.0
tenacity==9.0.0
python-multipart==0.0.12
pytest==8.3.3
pytest-asyncio==0.24.0
ruff==0.6.9
black==24.10.0
```

- [ ] **Step 2: Write pyproject.toml (tool config) and .gitignore**

`pyproject.toml`:
```toml
[tool.black]
line-length = 100
target-version = ["py312"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.pytest.ini_options]
asyncio_mode = "auto"
markers = ["live: hits real OpenAI APIs (requires OPENAI_API_KEY)"]
```

`.gitignore`:
```
__pycache__/
*.pyc
.env
.venv/
.pytest_cache/
.ruff_cache/
```

- [ ] **Step 3: Write .env.example**

```
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o
OPENAI_TRANSCRIBE_MODEL=whisper-1
MAX_ITERATIONS=10
MAX_FILE_MB=25
```

- [ ] **Step 4: Write the failing health test**

`tests/test_health.py`:
```python
from fastapi.testclient import TestClient
from app.main import app

def test_healthz():
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
```

- [ ] **Step 5: Run it to verify it fails**

Run: `pytest tests/test_health.py -v`
Expected: FAIL (ImportError / module `app.main` not found).

- [ ] **Step 6: Write config and app**

`app/__init__.py`: empty. `tests/__init__.py`: empty.

`app/config.py`:
```python
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    openai_transcribe_model: str = "whisper-1"
    max_iterations: int = 10
    max_file_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

`app/main.py`:
```python
import os
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Multimodal Agent")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))
```

- [ ] **Step 7: Run the test to verify it passes**

Run: `pytest tests/test_health.py -v`
Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add requirements.txt pyproject.toml .gitignore .env.example app tests
git commit -m "feat: project scaffolding, config, health check"
```

---

### Task 2: OpenAI client wrapper (DI-friendly, mockable)

**Files:**
- Create: `app/llm/__init__.py`, `app/llm/openai_client.py`
- Test: `tests/test_llm_client.py`

**Interfaces:**
- Produces: `LLMClient` with methods:
  - `chat(messages: list[dict], tools: list[dict] | None = None, stream: bool = False, model: str | None = None) -> ChatResult` where `ChatResult` has `.text: str`, `.tool_calls: list[ToolCall]`, `.usage: Usage`. `ToolCall` = `{id: str, name: str, arguments: dict}`. `Usage` = `{prompt_tokens: int, completion_tokens: int}`.
  - `vision(prompt: str, image_bytes: bytes, mime: str) -> ChatResult` (single image + text).
  - `transcribe(audio_bytes: bytes, filename: str) -> tuple[str, float]` returns `(text, duration_seconds)`.
- A `FakeLLMClient` test double lives in `tests/fakes.py`.

- [ ] **Step 1: Write the failing test**

`tests/test_llm_client.py`:
```python
from app.llm.openai_client import ChatResult, ToolCall, Usage


def test_chatresult_shape():
    r = ChatResult(text="hi", tool_calls=[ToolCall(id="1", name="t", arguments={"a": 1})],
                   usage=Usage(prompt_tokens=10, completion_tokens=5))
    assert r.text == "hi"
    assert r.tool_calls[0].name == "t"
    assert r.usage.prompt_tokens == 10
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_llm_client.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement the wrapper**

`app/llm/__init__.py`: empty.

`app/llm/openai_client.py`:
```python
from __future__ import annotations
import io
import json
from dataclasses import dataclass, field

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class LLMClient:
    def __init__(self, client: OpenAI | None = None, model: str | None = None):
        s = get_settings()
        self._client = client or OpenAI(api_key=s.openai_api_key)
        self._model = model or s.openai_model
        self._transcribe_model = s.openai_transcribe_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def chat(self, messages, tools=None, stream=False, model=None) -> ChatResult:
        kwargs = {"model": model or self._model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            calls.append(ToolCall(id=tc.id, name=tc.function.name,
                                  arguments=json.loads(tc.function.arguments or "{}")))
        usage = Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else Usage()
        return ChatResult(text=msg.content or "", tool_calls=calls, usage=usage)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def vision(self, prompt: str, image_bytes: bytes, mime: str) -> ChatResult:
        import base64
        b64 = base64.b64encode(image_bytes).decode()
        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]}]
        return self.chat(messages)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def transcribe(self, audio_bytes: bytes, filename: str) -> tuple[str, float]:
        buf = io.BytesIO(audio_bytes)
        buf.name = filename
        resp = self._client.audio.transcriptions.create(
            model=self._transcribe_model, file=buf, response_format="verbose_json")
        return resp.text, float(getattr(resp, "duration", 0.0) or 0.0)
```

- [ ] **Step 4: Add the FakeLLMClient test double**

`tests/fakes.py`:
```python
from app.llm.openai_client import ChatResult, ToolCall, Usage


class FakeLLMClient:
    """Scriptable LLM double. `responses` is a list of ChatResult returned in order."""

    def __init__(self, responses=None, transcript=("fake transcript", 12.0)):
        self.responses = list(responses or [])
        self.calls = []
        self._transcript = transcript

    def chat(self, messages, tools=None, stream=False, model=None) -> ChatResult:
        self.calls.append({"messages": messages, "tools": tools})
        if self.responses:
            return self.responses.pop(0)
        return ChatResult(text="ok", usage=Usage(1, 1))

    def vision(self, prompt, image_bytes, mime) -> ChatResult:
        return self.chat([{"role": "user", "content": prompt}])

    def transcribe(self, audio_bytes, filename) -> tuple[str, float]:
        return self._transcript


def result(text="", tool_calls=None, pt=10, ct=10) -> ChatResult:
    return ChatResult(text=text,
                      tool_calls=[ToolCall(**c) for c in (tool_calls or [])],
                      usage=Usage(pt, ct))
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_llm_client.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add app/llm tests/test_llm_client.py tests/fakes.py
git commit -m "feat: OpenAI client wrapper + fake double"
```

---

### Task 3: InputArtifact model and ingestion type detection

**Files:**
- Create: `app/ingestion/__init__.py`, `app/ingestion/artifact.py`, `app/ingestion/detect.py`
- Test: `tests/test_detect.py`

**Interfaces:**
- Produces: `InputArtifact` (dataclass): `id: str`, `kind: str` (one of `text|image|pdf|audio|unknown`), `filename: str`, `raw_text: str = ""`, `metadata: dict = {}`, `extraction_confidence: float | None = None`, `status: str = "pending"`, `error: str | None = None`; method `preview(n=400) -> str`.
- `detect_kind(filename: str, content_type: str | None) -> str`.

- [ ] **Step 1: Write the failing test**

`tests/test_detect.py`:
```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_detect.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement artifact + detect**

`app/ingestion/__init__.py`: empty.

`app/ingestion/artifact.py`:
```python
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class InputArtifact:
    id: str
    kind: str
    filename: str
    raw_text: str = ""
    metadata: dict = field(default_factory=dict)
    extraction_confidence: float | None = None
    status: str = "pending"
    error: str | None = None

    def preview(self, n: int = 400) -> str:
        t = self.raw_text.strip()
        return t if len(t) <= n else t[:n] + "…"
```

`app/ingestion/detect.py`:
```python
from __future__ import annotations

_EXT = {
    "png": "image", "jpg": "image", "jpeg": "image", "webp": "image", "gif": "image",
    "pdf": "pdf",
    "mp3": "audio", "wav": "audio", "m4a": "audio", "ogg": "audio", "flac": "audio",
    "txt": "text", "md": "text",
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_detect.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/ingestion tests/test_detect.py
git commit -m "feat: InputArtifact model + type detection"
```

---

### Task 4: Tool registry and base Tool abstraction

**Files:**
- Create: `app/tools/__init__.py`, `app/tools/base.py`, `app/tools/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Produces: `Tool` dataclass: `name: str`, `description: str`, `parameters: dict` (JSON schema), `fn: Callable[..., dict]`, `cost_weight: float` (relative est. of LLM tokens this tool consumes; 0 for pure-Python tools). `ToolContext` dataclass passed to every tool: `artifacts: dict[str, InputArtifact]`, `llm: LLMClient`, `emit: Callable[[dict], None]`.
- `ToolRegistry` with `register(tool)`, `get(name) -> Tool`, `openai_schemas() -> list[dict]`, `run(name, args, ctx) -> dict`. A module-level `registry = ToolRegistry()` and a `@tool(...)` decorator that registers a function. Tools receive `ctx` as first arg plus keyword args from the model.

- [ ] **Step 1: Write the failing test**

`tests/test_registry.py`:
```python
from app.tools.registry import ToolRegistry, tool, registry
from app.tools.base import ToolContext


def test_register_and_run():
    reg = ToolRegistry()

    @tool(reg, name="echo", description="echo text", parameters={
        "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
    def echo(ctx, text):
        return {"echoed": text}

    schemas = reg.openai_schemas()
    assert schemas[0]["function"]["name"] == "echo"
    ctx = ToolContext(artifacts={}, llm=None, emit=lambda e: None)
    assert reg.run("echo", {"text": "hi"}, ctx) == {"echoed": "hi"}


def test_unknown_tool_raises():
    reg = ToolRegistry()
    try:
        reg.get("nope")
        assert False
    except KeyError:
        pass
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_registry.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement base + registry**

`app/tools/__init__.py`: empty.

`app/tools/base.py`:
```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolContext:
    artifacts: dict
    llm: object
    emit: Callable[[dict], None]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]
    cost_weight: float = 0.0
```

`app/tools/registry.py`:
```python
from __future__ import annotations
from app.tools.base import Tool, ToolContext


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def add(self, t: Tool) -> None:
        self._tools[t.name] = t

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def openai_schemas(self) -> list[dict]:
        return [{"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.parameters,
        }} for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def cost_weight(self, name: str) -> float:
        return self._tools[name].cost_weight if name in self._tools else 0.0

    def run(self, name: str, args: dict, ctx: ToolContext) -> dict:
        return self.get(name).fn(ctx, **args)


def tool(reg: "ToolRegistry", *, name, description, parameters, cost_weight=0.0):
    def deco(fn):
        reg.add(Tool(name=name, description=description, parameters=parameters,
                     fn=fn, cost_weight=cost_weight))
        return fn
    return deco


registry = ToolRegistry()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_registry.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/tools/__init__.py app/tools/base.py app/tools/registry.py tests/test_registry.py
git commit -m "feat: tool registry + base abstraction"
```

---

### Task 5: Extraction tools — PDF, image OCR, audio, get_artifact_text

**Files:**
- Create: `app/tools/extract.py`
- Test: `tests/test_extract_tools.py`
- Fixtures: `tests/fixtures/` (generated in-test where possible)

**Interfaces:**
- Consumes: `ToolRegistry`/`tool` (Task 4), `ToolContext`, `LLMClient` (Task 2), `InputArtifact` (Task 3).
- Produces (all registered on module-level `registry`):
  - `parse_pdf(ctx, artifact_id) -> {text, page_count, ocr_pages, confidence}`
  - `ocr_image(ctx, artifact_id) -> {text, confidence}`
  - `transcribe_audio(ctx, artifact_id) -> {text, duration_seconds}`
  - `get_artifact_text(ctx, artifact_id) -> {text}`
- Each reads bytes from `ctx.artifacts[artifact_id].metadata["bytes"]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_extract_tools.py`:
```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_extract_tools.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement extraction tools**

`app/tools/extract.py`:
```python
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


@tool(registry, name="parse_pdf",
      description="Extract text from a PDF artifact; OCR pages that lack a text layer.",
      parameters=_ID_PARAM, cost_weight=1.0)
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
    return {"text": text, "page_count": page_count, "ocr_pages": ocr_pages,
            "confidence": confidence}


@tool(registry, name="ocr_image",
      description="OCR an image artifact, returning a cleaned transcript and confidence.",
      parameters=_ID_PARAM, cost_weight=1.0)
def ocr_image(ctx, artifact_id):
    art = _art(ctx, artifact_id)
    mime = art.metadata.get("content_type") or "image/png"
    prompt = ("Transcribe ALL text in this image verbatim, preserving code formatting and "
              "line breaks. Return only the transcribed text.")
    res = ctx.llm.vision(prompt, art.metadata["bytes"], mime)
    text = res.text.strip()
    confidence = 0.9 if text else 0.0
    return {"text": text, "confidence": confidence}


@tool(registry, name="transcribe_audio",
      description="Transcribe an audio artifact to text and report its duration in seconds.",
      parameters=_ID_PARAM, cost_weight=1.0)
def transcribe_audio(ctx, artifact_id):
    art = _art(ctx, artifact_id)
    text, duration = ctx.llm.transcribe(art.metadata["bytes"], art.filename)
    return {"text": text.strip(), "duration_seconds": duration}


@tool(registry, name="get_artifact_text",
      description="Return the full extracted text of an artifact by id.",
      parameters=_ID_PARAM, cost_weight=0.0)
def get_artifact_text(ctx, artifact_id):
    return {"text": _art(ctx, artifact_id).raw_text}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_extract_tools.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/tools/extract.py tests/test_extract_tools.py
git commit -m "feat: extraction tools (pdf, ocr, audio, get_text)"
```

---

### Task 6: Fetch tools — YouTube transcript and URL

**Files:**
- Create: `app/tools/fetch.py`, `app/util/urls.py`, `app/util/__init__.py`
- Test: `tests/test_fetch_tools.py`

**Interfaces:**
- Produces:
  - `app.util.urls.find_youtube_ids(text) -> list[str]` and `find_urls(text) -> list[str]`.
  - Tools on `registry`: `fetch_youtube_transcript(ctx, url) -> {transcript, available}`; `fetch_url(ctx, url) -> {text, title}`.
- `fetch_youtube_transcript` uses `youtube_transcript_api.YouTubeTranscriptApi.get_transcript`; on failure returns `{"transcript": "", "available": False}` with a message.

- [ ] **Step 1: Write the failing tests**

`tests/test_fetch_tools.py`:
```python
from app.util.urls import find_youtube_ids, find_urls


def test_find_youtube_ids():
    text = "watch https://www.youtube.com/watch?v=abc123XYZ_- now"
    assert "abc123XYZ_-" in find_youtube_ids(text)
    assert "dQw4w9WgXcQ" in find_youtube_ids("see https://youtu.be/dQw4w9WgXcQ")


def test_find_urls():
    urls = find_urls("docs at https://example.com/page and http://t.co/x")
    assert "https://example.com/page" in urls
    assert "http://t.co/x" in urls
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_fetch_tools.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement url utils + fetch tools**

`app/util/__init__.py`: empty.

`app/util/urls.py`:
```python
from __future__ import annotations
import re

_URL_RE = re.compile(r"https?://[^\s<>\"')]+")
_YT_RE = re.compile(
    r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([A-Za-z0-9_-]{11})")


def find_urls(text: str) -> list[str]:
    return list(dict.fromkeys(_URL_RE.findall(text or "")))


def find_youtube_ids(text: str) -> list[str]:
    return list(dict.fromkeys(_YT_RE.findall(text or "")))
```

`app/tools/fetch.py`:
```python
from __future__ import annotations
import httpx
from readability import Document
from youtube_transcript_api import YouTubeTranscriptApi

from app.tools.registry import registry, tool
from app.util.urls import find_youtube_ids

_URL_PARAM = {
    "type": "object",
    "properties": {"url": {"type": "string", "description": "URL to fetch"}},
    "required": ["url"],
}


@tool(registry, name="fetch_youtube_transcript",
      description="Fetch the transcript of a YouTube video given its URL or watch URL.",
      parameters=_URL_PARAM, cost_weight=0.0)
def fetch_youtube_transcript(ctx, url):
    ids = find_youtube_ids(url)
    if not ids:
        return {"transcript": "", "available": False,
                "message": "No YouTube video id found in the provided URL."}
    try:
        items = YouTubeTranscriptApi.get_transcript(ids[0])
        transcript = " ".join(i["text"] for i in items)
        return {"transcript": transcript, "available": True}
    except Exception as e:  # noqa: BLE001 - any fetch failure → graceful fallback
        return {"transcript": "", "available": False,
                "message": f"Transcript unavailable: {type(e).__name__}"}


@tool(registry, name="fetch_url",
      description="Fetch a web page and return its main readable text content and title.",
      parameters=_URL_PARAM, cost_weight=0.0)
def fetch_url(ctx, url):
    resp = httpx.get(url, timeout=20.0, follow_redirects=True,
                     headers={"User-Agent": "Mozilla/5.0 (multimodal-agent)"})
    resp.raise_for_status()
    doc = Document(resp.text)
    summary_html = doc.summary()
    text = re.sub(r"<[^>]+>", " ", summary_html)
    text = re.sub(r"\s+", " ", text).strip()
    return {"text": text, "title": doc.short_title()}


import re  # noqa: E402  (used in fetch_url)
```

> Note: move `import re` to the top of the file when implementing; it is shown last only for clarity. Final file must have all imports at the top.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_fetch_tools.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/util app/tools/fetch.py tests/test_fetch_tools.py
git commit -m "feat: youtube + url fetch tools and url utils"
```

---

### Task 7: Reasoning tools — summarize, analyze_sentiment, explain_code

**Files:**
- Create: `app/tools/reason.py`
- Test: `tests/test_reason_tools.py`

**Interfaces:**
- Produces tools on `registry`:
  - `summarize(ctx, text) -> {one_line, bullets: list[str], five_sentence}` (exactly 3 bullets).
  - `analyze_sentiment(ctx, text) -> {label, confidence, justification}`.
  - `explain_code(ctx, code) -> {language, explanation, bugs: list[str], time_complexity}`.
- All call `ctx.llm.chat(...)` with a JSON-instruction prompt and parse JSON from the result.

- [ ] **Step 1: Write the failing tests**

`tests/test_reason_tools.py`:
```python
import json
from app.tools.reason import registry as rz
from app.tools.base import ToolContext
from tests.fakes import FakeLLMClient, result


def _ctx(llm):
    return ToolContext(artifacts={}, llm=llm, emit=lambda e: None)


def test_summarize_parses_three_part():
    payload = {"one_line": "It ships.",
               "bullets": ["a", "b", "c"],
               "five_sentence": "S1. S2. S3. S4. S5."}
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    out = rz.run("summarize", {"text": "long text"}, _ctx(llm))
    assert out["one_line"] == "It ships."
    assert len(out["bullets"]) == 3


def test_sentiment_parses():
    payload = {"label": "positive", "confidence": 0.92, "justification": "praise words"}
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    out = rz.run("analyze_sentiment", {"text": "I love it"}, _ctx(llm))
    assert out["label"] == "positive"
    assert out["confidence"] == 0.92


def test_explain_code_parses():
    payload = {"language": "python", "explanation": "loops", "bugs": ["off by one"],
               "time_complexity": "O(n)"}
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    out = rz.run("explain_code", {"code": "for i in range(n): ..."}, _ctx(llm))
    assert out["language"] == "python"
    assert out["time_complexity"] == "O(n)"
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_reason_tools.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement reasoning tools**

`app/tools/reason.py`:
```python
from __future__ import annotations
import json

from app.tools.registry import registry, tool

_TEXT_PARAM = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}
_CODE_PARAM = {
    "type": "object",
    "properties": {"code": {"type": "string"}},
    "required": ["code"],
}


def _json_chat(ctx, system: str, user: str) -> dict:
    res = ctx.llm.chat([
        {"role": "system", "content": system + " Respond with ONLY valid minified JSON."},
        {"role": "user", "content": user},
    ])
    raw = res.text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])


@tool(registry, name="summarize",
      description="Summarize text into a 1-line summary, exactly 3 bullets, and a 5-sentence summary.",
      parameters=_TEXT_PARAM, cost_weight=1.0)
def summarize(ctx, text):
    out = _json_chat(
        ctx,
        'Summarizer. Keys: "one_line" (string), "bullets" (array of EXACTLY 3 strings), '
        '"five_sentence" (string of exactly 5 sentences).',
        text)
    out["bullets"] = (out.get("bullets") or [])[:3]
    return {"one_line": out.get("one_line", ""), "bullets": out["bullets"],
            "five_sentence": out.get("five_sentence", "")}


@tool(registry, name="analyze_sentiment",
      description="Classify sentiment with a label, confidence (0-1), and one-line justification.",
      parameters=_TEXT_PARAM, cost_weight=1.0)
def analyze_sentiment(ctx, text):
    out = _json_chat(
        ctx,
        'Sentiment analyzer. Keys: "label" (positive|negative|neutral|mixed), '
        '"confidence" (number 0-1), "justification" (one sentence).',
        text)
    return {"label": out.get("label", "neutral"),
            "confidence": float(out.get("confidence", 0.0)),
            "justification": out.get("justification", "")}


@tool(registry, name="explain_code",
      description="Explain code: detect language, explain behavior, list bugs, give time complexity.",
      parameters=_CODE_PARAM, cost_weight=1.0)
def explain_code(ctx, code):
    out = _json_chat(
        ctx,
        'Code reviewer. Keys: "language" (string), "explanation" (string), '
        '"bugs" (array of strings, empty if none), "time_complexity" (Big-O string).',
        code)
    return {"language": out.get("language", "unknown"),
            "explanation": out.get("explanation", ""),
            "bugs": out.get("bugs", []),
            "time_complexity": out.get("time_complexity", "unknown")}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_reason_tools.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/tools/reason.py tests/test_reason_tools.py
git commit -m "feat: reasoning tools (summarize, sentiment, explain_code)"
```

---

### Task 8: Tool aggregation module + cost estimator

**Files:**
- Create: `app/tools/all_tools.py`, `app/agent/__init__.py`, `app/agent/cost.py`
- Test: `tests/test_cost.py`, `tests/test_all_tools.py`

**Interfaces:**
- Produces: `app.tools.all_tools.registry` — the single shared registry with every tool imported/registered (importing the module guarantees all tool modules are loaded).
- `app.agent.cost.estimate_plan_cost(plan: list[dict], registry, model: str) -> dict` → `{usd, tokens, per_step: list[{tool, tokens, usd}]}` using a per-1K price table and `cost_weight` × a base token estimate.
- `app.agent.cost.usage_cost(prompt_tokens, completion_tokens, model) -> float`.

- [ ] **Step 1: Write the failing tests**

`tests/test_all_tools.py`:
```python
def test_all_tools_registered():
    from app.tools.all_tools import registry
    names = set(registry.names())
    assert {"parse_pdf", "ocr_image", "transcribe_audio", "get_artifact_text",
            "fetch_youtube_transcript", "fetch_url",
            "summarize", "analyze_sentiment", "explain_code"} <= names
```

`tests/test_cost.py`:
```python
from app.agent.cost import estimate_plan_cost, usage_cost
from app.tools.all_tools import registry


def test_estimate_plan_cost_positive():
    plan = [{"tool": "parse_pdf"}, {"tool": "summarize"}, {"tool": "get_artifact_text"}]
    est = estimate_plan_cost(plan, registry, "gpt-4o")
    assert est["usd"] >= 0.0
    assert len(est["per_step"]) == 3
    # get_artifact_text has cost_weight 0 → contributes 0 tokens
    zero = [s for s in est["per_step"] if s["tool"] == "get_artifact_text"][0]
    assert zero["tokens"] == 0


def test_usage_cost_matches_table():
    c = usage_cost(1000, 1000, "gpt-4o")
    assert round(c, 4) == round(0.0025 + 0.01, 4)
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_cost.py tests/test_all_tools.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement aggregation + cost**

`app/tools/all_tools.py`:
```python
# Importing each tool module registers its tools on the shared registry.
from app.tools.registry import registry  # noqa: F401
import app.tools.extract  # noqa: F401
import app.tools.fetch  # noqa: F401
import app.tools.reason  # noqa: F401
```

`app/agent/__init__.py`: empty.

`app/agent/cost.py`:
```python
from __future__ import annotations

# USD per 1K tokens (input, output).
PRICES = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
}
_BASE_TOKENS_PER_STEP = 1500  # rough input+output estimate for a weighted tool step


def usage_cost(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    pin, pout = PRICES.get(model, PRICES["gpt-4o"])
    return prompt_tokens / 1000 * pin + completion_tokens / 1000 * pout


def estimate_plan_cost(plan: list[dict], registry, model: str) -> dict:
    pin, pout = PRICES.get(model, PRICES["gpt-4o"])
    per_step, total_tokens, total_usd = [], 0, 0.0
    for step in plan:
        name = step.get("tool", "")
        weight = registry.cost_weight(name)
        tokens = int(_BASE_TOKENS_PER_STEP * weight)
        # assume ~70% input / 30% output split for estimate
        usd = (tokens * 0.7) / 1000 * pin + (tokens * 0.3) / 1000 * pout
        per_step.append({"tool": name, "tokens": tokens, "usd": round(usd, 5)})
        total_tokens += tokens
        total_usd += usd
    return {"usd": round(total_usd, 5), "tokens": total_tokens, "per_step": per_step}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cost.py tests/test_all_tools.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/tools/all_tools.py app/agent/__init__.py app/agent/cost.py tests/test_cost.py tests/test_all_tools.py
git commit -m "feat: tool aggregation + cost estimator"
```

---

### Task 9: Trace recorder

**Files:**
- Create: `app/agent/trace.py`
- Test: `tests/test_trace.py`

**Interfaces:**
- Produces: `Tracer` with `.events: list[dict]`, methods `plan(plan, estimate)`, `tool_call(step, tool, args)`, `tool_result(step, tool, summary, tokens, usd, duration)`, `clarification(question)`, `final(text)`, `error(step, tool, message)`. Each appends a dict `{step, type, ...}` and calls an optional `emit` callback. `summarize_args(args)->str` truncates long values.

- [ ] **Step 1: Write the failing test**

`tests/test_trace.py`:
```python
from app.agent.trace import Tracer


def test_tracer_records_and_emits():
    seen = []
    t = Tracer(emit=seen.append)
    t.plan([{"tool": "parse_pdf", "why": "extract"}], {"usd": 0.01})
    t.tool_call(1, "parse_pdf", {"artifact_id": "p1"})
    t.tool_result(1, "parse_pdf", "got 3 pages", tokens=100, usd=0.001, duration=0.5)
    t.final("done")
    types = [e["type"] for e in t.events]
    assert types == ["plan", "tool_call", "tool_result", "final"]
    assert len(seen) == 4
    assert t.events[0]["estimate"]["usd"] == 0.01
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_trace.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement tracer**

`app/agent/trace.py`:
```python
from __future__ import annotations
from typing import Callable


def summarize_args(args: dict, n: int = 120) -> str:
    parts = []
    for k, v in (args or {}).items():
        s = str(v)
        parts.append(f"{k}={s if len(s) <= n else s[:n] + '…'}")
    return ", ".join(parts)


class Tracer:
    def __init__(self, emit: Callable[[dict], None] | None = None):
        self.events: list[dict] = []
        self._emit = emit or (lambda e: None)

    def _add(self, event: dict) -> None:
        self.events.append(event)
        self._emit(event)

    def plan(self, plan, estimate):
        self._add({"step": 0, "type": "plan", "plan": plan, "estimate": estimate})

    def tool_call(self, step, tool, args):
        self._add({"step": step, "type": "tool_call", "tool": tool,
                   "args_summary": summarize_args(args)})

    def tool_result(self, step, tool, summary, tokens=0, usd=0.0, duration=0.0):
        self._add({"step": step, "type": "tool_result", "tool": tool,
                   "result_summary": summary, "tokens": tokens, "usd": round(usd, 5),
                   "duration": round(duration, 3)})

    def clarification(self, question):
        self._add({"step": -1, "type": "clarification", "question": question})

    def error(self, step, tool, message):
        self._add({"step": step, "type": "error", "tool": tool, "message": message})

    def final(self, text):
        self._add({"step": 99, "type": "final", "text": text})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_trace.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/agent/trace.py tests/test_trace.py
git commit -m "feat: trace recorder"
```

---

### Task 10: Planner

**Files:**
- Create: `app/agent/planner.py`
- Test: `tests/test_planner.py`

**Interfaces:**
- Consumes: `LLMClient.chat`, `registry.openai_schemas()`, artifact manifest.
- Produces: `build_manifest(artifacts: dict) -> str` (human-readable list with id/kind/filename/preview); `make_plan(llm, registry, query, artifacts, model) -> PlanResult` where `PlanResult` = dataclass `{needs_clarification: bool, clarifying_question: str | None, plan: list[dict]}` (each plan step `{tool, why}`). The planner prompt instructs the model to return JSON and to set `needs_clarification` when intent is ambiguous or multiple tasks equally plausible.

- [ ] **Step 1: Write the failing tests**

`tests/test_planner.py`:
```python
import json
from app.agent.planner import make_plan, build_manifest, PlanResult
from app.ingestion.artifact import InputArtifact
from app.tools.all_tools import registry
from tests.fakes import FakeLLMClient, result


def _arts():
    a = InputArtifact(id="p1", kind="pdf", filename="notes.pdf", raw_text="Action items: X")
    return {"p1": a}


def test_make_plan_returns_steps():
    payload = {"needs_clarification": False, "clarifying_question": None,
               "plan": [{"tool": "get_artifact_text", "why": "read pdf"},
                        {"tool": "answer", "why": "return action items"}]}
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    pr = make_plan(llm, registry, "What are the action items?", _arts(), "gpt-4o")
    assert isinstance(pr, PlanResult)
    assert pr.needs_clarification is False
    assert pr.plan[0]["tool"] == "get_artifact_text"


def test_make_plan_clarifies():
    payload = {"needs_clarification": True,
               "clarifying_question": "Summary or sentiment?", "plan": []}
    llm = FakeLLMClient(responses=[result(text=json.dumps(payload))])
    pr = make_plan(llm, registry, "do something", _arts(), "gpt-4o")
    assert pr.needs_clarification is True
    assert "sentiment" in pr.clarifying_question


def test_build_manifest_lists_artifacts():
    m = build_manifest(_arts())
    assert "p1" in m and "pdf" in m and "notes.pdf" in m
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_planner.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement planner**

`app/agent/planner.py`:
```python
from __future__ import annotations
import json
from dataclasses import dataclass


@dataclass
class PlanResult:
    needs_clarification: bool
    clarifying_question: str | None
    plan: list[dict]


def build_manifest(artifacts: dict) -> str:
    if not artifacts:
        return "(no files attached)"
    lines = []
    for a in artifacts.values():
        lines.append(f"- id={a.id} kind={a.kind} filename={a.filename!r} "
                     f"preview={a.preview(200)!r}")
    return "\n".join(lines)


_SYSTEM = """You are the planner for a multimodal agent. You are given the user's query, a \
manifest of attached input artifacts, and the catalog of available tools. Produce a MINIMAL \
ordered plan of tool calls that will accomplish the user's goal, ending with the 'answer' tool.

Rules:
- Extraction tools (parse_pdf, ocr_image, transcribe_audio) read attached files by artifact id.
- If the query implies following a link found inside an input (e.g. a YouTube URL in a PDF), \
include the extraction step then the fetch step.
- If intent is ambiguous OR multiple distinct tasks are equally plausible, set \
needs_clarification=true and provide ONE short clarifying_question; leave plan empty.
- Respond with ONLY minified JSON: {"needs_clarification": bool, "clarifying_question": str|null, \
"plan": [{"tool": str, "why": str}]}."""


def make_plan(llm, registry, query: str, artifacts: dict, model: str) -> PlanResult:
    tool_lines = "\n".join(
        f"- {s['function']['name']}: {s['function']['description']}"
        for s in registry.openai_schemas())
    user = (f"USER QUERY:\n{query}\n\nATTACHED ARTIFACTS:\n{build_manifest(artifacts)}\n\n"
            f"AVAILABLE TOOLS:\n{tool_lines}\n\nAlso available terminal tools: "
            f"answer (final text), clarify (ask a question).")
    res = llm.chat([{"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": user}], model=model)
    raw = res.text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
    data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    return PlanResult(
        needs_clarification=bool(data.get("needs_clarification")),
        clarifying_question=data.get("clarifying_question"),
        plan=data.get("plan") or [])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_planner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/agent/planner.py tests/test_planner.py
git commit -m "feat: agent planner with clarification support"
```

---

### Task 11: Executor (ReAct loop with adaptation, clarification, partial results)

**Files:**
- Create: `app/agent/executor.py`
- Test: `tests/test_executor.py`

**Interfaces:**
- Consumes: `LLMClient.chat` (with `tools=`), `registry` (run + schemas), `ToolContext`, `Tracer`, `usage_cost`, `make_plan`/`PlanResult`, `build_manifest`.
- Produces: `run_agent(llm, registry, query, artifacts, settings, emit=None) -> AgentResult` where `AgentResult` = `{type: "final"|"clarification", text|question, trace: list[dict], cost_usd, plan, estimate}`. The executor:
  1. calls `make_plan`; if clarification needed → emit + return.
  2. seeds a message list with system + manifest + plan; loops up to `max_iterations`.
  3. on each turn, calls `chat(tools=schemas + answer/clarify)`; runs requested tool via registry into `ToolContext`; appends a `tool` message; records trace + accrues cost. A tool that raises → `tracer.error`, append error message, continue (partial results).
  4. terminates on `answer`/`clarify` tool call or when the model returns plain text (treated as the final answer).

- [ ] **Step 1: Write the failing tests**

`tests/test_executor.py`:
```python
import json
from app.agent.executor import run_agent
from app.ingestion.artifact import InputArtifact
from app.tools.all_tools import registry
from app.config import Settings
from tests.fakes import FakeLLMClient, result


def _settings():
    return Settings(openai_api_key="x", max_iterations=5)


def _pdf_artifact():
    a = InputArtifact(id="p1", kind="pdf", filename="notes.pdf",
                      raw_text="Action items: ship the build; email the client")
    return {"p1": a}


def test_executor_runs_plan_to_final():
    plan_resp = result(text=json.dumps({
        "needs_clarification": False, "clarifying_question": None,
        "plan": [{"tool": "get_artifact_text", "why": "read"},
                 {"tool": "answer", "why": "respond"}]}))
    # turn 1: call get_artifact_text; turn 2: answer
    turn1 = result(tool_calls=[{"id": "c1", "name": "get_artifact_text",
                                "arguments": {"artifact_id": "p1"}}])
    turn2 = result(tool_calls=[{"id": "c2", "name": "answer",
                                "arguments": {"text": "Action items: ship build; email client"}}])
    llm = FakeLLMClient(responses=[plan_resp, turn1, turn2])
    out = run_agent(llm, registry, "What are the action items?", _pdf_artifact(), _settings())
    assert out["type"] == "final"
    assert "ship build" in out["text"]
    assert any(e["type"] == "tool_result" for e in out["trace"])


def test_executor_returns_clarification():
    plan_resp = result(text=json.dumps({
        "needs_clarification": True, "clarifying_question": "Summary or sentiment?",
        "plan": []}))
    llm = FakeLLMClient(responses=[plan_resp])
    out = run_agent(llm, registry, "do it", _pdf_artifact(), _settings())
    assert out["type"] == "clarification"
    assert "sentiment" in out["question"]


def test_executor_handles_tool_error_and_continues():
    plan_resp = result(text=json.dumps({"needs_clarification": False,
                                         "clarifying_question": None, "plan": []}))
    # ask for parse_pdf on a missing artifact id → KeyError inside tool
    turn1 = result(tool_calls=[{"id": "c1", "name": "parse_pdf",
                                "arguments": {"artifact_id": "MISSING"}}])
    turn2 = result(tool_calls=[{"id": "c2", "name": "answer",
                                "arguments": {"text": "Could not read the PDF."}}])
    llm = FakeLLMClient(responses=[plan_resp, turn1, turn2])
    out = run_agent(llm, registry, "read pdf", _pdf_artifact(), _settings())
    assert out["type"] == "final"
    assert any(e["type"] == "error" for e in out["trace"])
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_executor.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement executor**

`app/agent/executor.py`:
```python
from __future__ import annotations
import json
import time

from app.agent.cost import estimate_plan_cost, usage_cost
from app.agent.planner import make_plan, build_manifest
from app.agent.trace import Tracer
from app.tools.base import ToolContext

_TERMINALS = {
    "answer": {"type": "function", "function": {
        "name": "answer", "description": "Return the final text answer to the user.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                       "required": ["text"]}}},
    "clarify": {"type": "function", "function": {
        "name": "clarify", "description": "Ask the user one short clarifying question.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}},
                       "required": ["question"]}}},
}

_SYSTEM = """You are a multimodal agent executor. Follow the plan but ADAPT if a tool result \
makes a step unnecessary or reveals a new required step (e.g. a YouTube URL discovered in a PDF). \
Call exactly one tool per turn. When you have enough to answer, call 'answer' with text-only \
content. If the task is genuinely ambiguous, call 'clarify'. Never invent file contents — read \
them with the extraction/get_artifact_text tools."""


def run_agent(llm, registry, query, artifacts, settings, emit=None):
    tracer = Tracer(emit=emit)
    model = settings.openai_model
    pr = make_plan(llm, registry, query, artifacts, model)
    estimate = estimate_plan_cost(pr.plan, registry, model)

    if pr.needs_clarification:
        tracer.clarification(pr.clarifying_question)
        return {"type": "clarification", "question": pr.clarifying_question,
                "trace": tracer.events, "cost_usd": 0.0, "plan": pr.plan, "estimate": estimate}

    tracer.plan(pr.plan, estimate)
    schemas = registry.openai_schemas() + list(_TERMINALS.values())
    ctx = ToolContext(artifacts=artifacts, llm=llm, emit=tracer._emit)

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content":
            f"QUERY:\n{query}\n\nARTIFACTS:\n{build_manifest(artifacts)}\n\n"
            f"PLAN:\n{json.dumps(pr.plan)}"},
    ]
    total_cost = 0.0
    step = 0
    for _ in range(settings.max_iterations):
        res = llm.chat(messages, tools=schemas, model=model)
        total_cost += usage_cost(res.usage.prompt_tokens, res.usage.completion_tokens, model)

        if not res.tool_calls:
            if res.text.strip():
                tracer.final(res.text.strip())
                return _final(res.text.strip(), tracer, total_cost, pr.plan, estimate)
            continue

        call = res.tool_calls[0]
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": json.dumps(call.arguments)}}]})

        if call.name == "answer":
            text = call.arguments.get("text", "")
            tracer.final(text)
            return _final(text, tracer, total_cost, pr.plan, estimate)
        if call.name == "clarify":
            q = call.arguments.get("question", "")
            tracer.clarification(q)
            return {"type": "clarification", "question": q, "trace": tracer.events,
                    "cost_usd": round(total_cost, 5), "plan": pr.plan, "estimate": estimate}

        step += 1
        tracer.tool_call(step, call.name, call.arguments)
        t0 = time.time()
        try:
            out = registry.run(call.name, call.arguments, ctx)
            summary = json.dumps(out)[:300]
            tracer.tool_result(step, call.name, summary, duration=time.time() - t0)
            tool_content = json.dumps(out)
        except Exception as e:  # noqa: BLE001 - partial results / graceful degradation
            msg = f"{type(e).__name__}: {e}"
            tracer.error(step, call.name, msg)
            tool_content = json.dumps({"error": msg})
        messages.append({"role": "tool", "tool_call_id": call.id, "content": tool_content})

    # iteration cap hit → best-effort final
    tracer.final("Reached step limit before completing the task.")
    return _final("Reached step limit before completing the task.",
                  tracer, total_cost, pr.plan, estimate)


def _final(text, tracer, cost, plan, estimate):
    return {"type": "final", "text": text, "trace": tracer.events,
            "cost_usd": round(cost, 5), "plan": plan, "estimate": estimate}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_executor.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/agent/executor.py tests/test_executor.py
git commit -m "feat: ReAct executor with adaptation, clarification, partial results"
```

---

### Task 12: Ingestion runner (files → artifacts with extraction)

**Files:**
- Create: `app/ingestion/runner.py`
- Test: `tests/test_ingestion_runner.py`

**Interfaces:**
- Consumes: `detect_kind`, `InputArtifact`, extraction tools via `registry`, `ToolContext`.
- Produces: `ingest(files: list[tuple[str, str|None, bytes]], text: str | None, llm, registry, settings, emit=None) -> dict[str, InputArtifact]`. For each file: detect kind, build artifact, store bytes in `metadata["bytes"]` + `metadata["content_type"]`, then run the matching extraction tool to populate `raw_text`/`extraction_confidence`/`status`. Oversized files (> `max_file_mb`) → status `error`, message set, skipped. A `text` input becomes an artifact with `raw_text=text`. Emits `extracted` trace events.

- [ ] **Step 1: Write the failing tests**

`tests/test_ingestion_runner.py`:
```python
import fitz
from app.ingestion.runner import ingest
from app.tools.all_tools import registry
from app.config import Settings
from tests.fakes import FakeLLMClient


def _pdf_bytes(text="Hello PDF"):
    doc = fitz.open(); p = doc.new_page(); p.insert_text((72, 72), text)
    data = doc.tobytes(); doc.close(); return data


def test_ingest_text_and_pdf():
    files = [("notes.pdf", "application/pdf", _pdf_bytes("Quarterly report"))]
    arts = ingest(files, "summarize this", FakeLLMClient(), registry,
                  Settings(openai_api_key="x"))
    kinds = sorted(a.kind for a in arts.values())
    assert kinds == ["pdf", "text"]
    pdf = [a for a in arts.values() if a.kind == "pdf"][0]
    assert "Quarterly report" in pdf.raw_text
    assert pdf.status == "done"


def test_ingest_rejects_oversized():
    big = b"0" * (2 * 1024 * 1024)
    files = [("huge.mp3", "audio/mpeg", big)]
    arts = ingest(files, None, FakeLLMClient(), registry,
                  Settings(openai_api_key="x", max_file_mb=1))
    a = list(arts.values())[0]
    assert a.status == "error"
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_ingestion_runner.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement ingestion runner**

`app/ingestion/runner.py`:
```python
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
        artifacts[tid] = InputArtifact(id=tid, kind="text", filename="query.txt",
                                       raw_text=text.strip(), status="done",
                                       extraction_confidence=1.0)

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
            emit({"type": "extracted", "artifact_id": aid, "status": "error",
                  "error": art.error})
            continue

        tool_name = _KIND_TOOL.get(kind)
        if not tool_name:
            art.status = "error"
            art.error = f"Unsupported file type: {kind}"
            emit({"type": "extracted", "artifact_id": aid, "status": "error",
                  "error": art.error})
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
        emit({"type": "extracted", "artifact_id": aid, "kind": kind,
              "filename": filename, "status": art.status,
              "confidence": art.extraction_confidence,
              "preview": art.preview(500), "error": art.error})

    return artifacts
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ingestion_runner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/ingestion/runner.py tests/test_ingestion_runner.py
git commit -m "feat: ingestion runner (files -> extracted artifacts)"
```

---

### Task 13: Chat API endpoint with SSE

**Files:**
- Create: `app/api/__init__.py`, `app/api/chat.py`
- Modify: `app/main.py` (include router, conversation store)
- Test: `tests/test_chat_api.py`

**Interfaces:**
- Consumes: `ingest`, `run_agent`, `get_settings`, `LLMClient`, shared `registry`.
- Produces: `POST /api/chat` accepting multipart form: `text: str`, `files: list[UploadFile]`, optional `conversation_id`. Returns `text/event-stream`. SSE events (one JSON per `data:` line) with a top-level `event` key: `extracted`, `plan`, `trace`, `final`, `clarification`, `cost`, `done`. Dependency-injected `get_llm()` so tests can override. In-memory `CONVERSATIONS: dict[str, list]` keyed by `conversation_id` storing prior (query, artifacts) so a follow-up reply continues — for this build, a follow-up message re-runs the agent with the prior artifacts merged in.

- [ ] **Step 1: Write the failing test**

`tests/test_chat_api.py`:
```python
import json
from fastapi.testclient import TestClient
from app.main import app
from app.api.chat import get_llm
from tests.fakes import FakeLLMClient, result


def _script():
    plan = result(text=json.dumps({"needs_clarification": False,
                                   "clarifying_question": None,
                                   "plan": [{"tool": "answer", "why": "respond"}]}))
    answer = result(tool_calls=[{"id": "c1", "name": "answer",
                                 "arguments": {"text": "Hello there!"}}])
    return FakeLLMClient(responses=[plan, answer])


def test_chat_endpoint_streams_final():
    app.dependency_overrides[get_llm] = lambda: _script()
    client = TestClient(app)
    resp = client.post("/api/chat", data={"text": "hi"})
    assert resp.status_code == 200
    body = resp.text
    assert '"event": "final"' in body or '"event":"final"' in body
    assert "Hello there!" in body
    assert '"event": "done"' in body or '"event":"done"' in body
    app.dependency_overrides.clear()
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_chat_api.py -v`
Expected: FAIL (router not found / 404).

- [ ] **Step 3: Implement the endpoint**

`app/api/__init__.py`: empty.

`app/api/chat.py`:
```python
from __future__ import annotations
import json
import queue
import threading

from fastapi import APIRouter, Depends, Form, UploadFile, File
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.llm.openai_client import LLMClient
from app.tools.all_tools import registry
from app.ingestion.runner import ingest
from app.agent.executor import run_agent

router = APIRouter()
CONVERSATIONS: dict[str, dict] = {}


def get_llm() -> LLMClient:
    return LLMClient()


def _sse(event: str, payload: dict) -> str:
    return f"data: {json.dumps({'event': event, **payload})}\n\n"


@router.post("/api/chat")
async def chat(text: str = Form(""), conversation_id: str = Form(""),
               files: list[UploadFile] = File(default=[]), llm=Depends(get_llm)):
    settings = get_settings()
    raw_files = [(f.filename, f.content_type, await_read(f)) for f in files]

    def generate():
        q: "queue.Queue" = queue.Queue()
        emit = q.put

        def work():
            try:
                artifacts = ingest(raw_files, text, llm, registry, settings, emit=emit)
                if conversation_id and conversation_id in CONVERSATIONS:
                    artifacts.update(CONVERSATIONS[conversation_id]["artifacts"])
                result = run_agent(llm, registry, text, artifacts, settings, emit=emit)
                if conversation_id:
                    CONVERSATIONS[conversation_id] = {"artifacts": artifacts}
                q.put({"type": "_result", "result": result})
            except Exception as e:  # noqa: BLE001
                q.put({"type": "_result",
                       "result": {"type": "final", "text": f"Error: {e}",
                                  "trace": [], "cost_usd": 0.0, "estimate": {}}})
            finally:
                q.put({"type": "_end"})

        threading.Thread(target=work, daemon=True).start()
        final = None
        while True:
            item = q.get()
            if item.get("type") == "_end":
                break
            if item.get("type") == "_result":
                final = item["result"]
                continue
            etype = item.get("type")
            if etype == "extracted":
                yield _sse("extracted", item)
            elif etype == "plan":
                yield _sse("plan", {"plan": item["plan"], "estimate": item["estimate"]})
            else:
                yield _sse("trace", item)
        if final:
            if final["type"] == "clarification":
                yield _sse("clarification", {"question": final["question"]})
            else:
                yield _sse("final", {"text": final["text"]})
            yield _sse("cost", {"estimate": final.get("estimate", {}),
                                "actual_usd": final.get("cost_usd", 0.0)})
        yield _sse("done", {})

    return StreamingResponse(generate(), media_type="text/event-stream")


def await_read(f: UploadFile) -> bytes:
    """Read an UploadFile synchronously (SpooledTemporaryFile under the hood)."""
    f.file.seek(0)
    return f.file.read()
```

> Implementation note: `raw_files` reads happen in the async handler before the sync generator; `await_read` reads the underlying spooled file directly (no `await`). Keep it exactly as written.

- [ ] **Step 4: Wire the router into main.py**

Modify `app/main.py` — add after `app = FastAPI(...)`:
```python
from app.api.chat import router as chat_router  # noqa: E402
app.include_router(chat_router)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_chat_api.py -v`
Expected: PASS.

- [ ] **Step 6: Run the full suite + lint**

Run: `pytest -q && ruff check . && black --check .`
Expected: all pass (run `black .` first if formatting fails).

- [ ] **Step 7: Commit**

```bash
git add app/api app/main.py tests/test_chat_api.py
git commit -m "feat: /api/chat SSE endpoint wired into app"
```

---

### Task 14: Frontend chat UI

**Files:**
- Create: `app/static/index.html`, `app/static/app.js`
- Test: manual (Step 4) — no unit test for static assets.

**Interfaces:**
- Consumes: `POST /api/chat` SSE events (`extracted`, `plan`, `trace`, `final`, `clarification`, `cost`, `done`).
- Produces: a single-page chat UI with: text input, multi-file upload (image/pdf/audio), a chat thread, an Extracted-Text panel, and a Plan/Trace panel that updates live; shows estimated + actual cost. Sends a stable `conversation_id` (generated once per page load) so follow-ups continue.

- [ ] **Step 1: Write index.html**

`app/static/index.html`:
```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Multimodal Agent</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-800">
  <div class="max-w-6xl mx-auto p-4 grid grid-cols-3 gap-4 h-screen">
    <section class="col-span-2 flex flex-col bg-white rounded-xl shadow p-4">
      <h1 class="text-lg font-semibold mb-2">Multimodal Agent</h1>
      <div id="thread" class="flex-1 overflow-y-auto space-y-3 mb-3"></div>
      <form id="form" class="border-t pt-3 space-y-2">
        <input id="files" type="file" multiple
               accept="image/*,application/pdf,audio/*"
               class="block w-full text-sm" />
        <div class="flex gap-2">
          <input id="text" type="text" placeholder="Ask something, or describe the task…"
                 class="flex-1 border rounded-lg px-3 py-2" />
          <button class="bg-slate-800 text-white rounded-lg px-4">Send</button>
        </div>
      </form>
    </section>
    <aside class="flex flex-col gap-4 overflow-y-auto">
      <div class="bg-white rounded-xl shadow p-3">
        <h2 class="font-semibold text-sm mb-1">Extracted Text</h2>
        <div id="extracted" class="text-xs space-y-2 text-slate-600"></div>
      </div>
      <div class="bg-white rounded-xl shadow p-3">
        <h2 class="font-semibold text-sm mb-1">Plan &amp; Tool Trace</h2>
        <div id="cost" class="text-xs text-emerald-700 mb-1"></div>
        <ol id="trace" class="text-xs space-y-1 list-decimal list-inside text-slate-600"></ol>
      </div>
    </aside>
  </div>
  <script src="/static/app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Write app.js (SSE via fetch stream reader)**

`app/static/app.js`:
```javascript
const conversationId = "c_" + Math.random().toString(36).slice(2);
const $ = (id) => document.getElementById(id);

function bubble(role, text) {
  const div = document.createElement("div");
  div.className = role === "user"
    ? "text-right" : "text-left";
  div.innerHTML = `<span class="inline-block px-3 py-2 rounded-lg ${
    role === "user" ? "bg-slate-800 text-white" : "bg-slate-100"
  } whitespace-pre-wrap text-sm">${text}</span>`;
  $("thread").appendChild(div);
  $("thread").scrollTop = $("thread").scrollHeight;
  return div.querySelector("span");
}

function addTrace(label, cls = "") {
  const li = document.createElement("li");
  li.className = cls;
  li.textContent = label;
  $("trace").appendChild(li);
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  const files = $("files").files;
  if (!text && files.length === 0) return;
  bubble("user", text || `(${files.length} file(s))`);
  $("text").value = "";
  $("extracted").innerHTML = "";
  $("trace").innerHTML = "";
  $("cost").textContent = "";

  const fd = new FormData();
  fd.append("text", text);
  fd.append("conversation_id", conversationId);
  for (const f of files) fd.append("files", f);

  const resp = await fetch("/api/chat", { method: "POST", body: fd });
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let answerSpan = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const part of parts) {
      const line = part.replace(/^data: /, "").trim();
      if (!line) continue;
      const ev = JSON.parse(line);
      handle(ev, () => (answerSpan ||= bubble("agent", "")));
    }
  }
  $("files").value = "";
});

function handle(ev, getAnswer) {
  switch (ev.event) {
    case "extracted": {
      const d = document.createElement("div");
      d.className = "border rounded p-1";
      d.innerHTML = `<b>${ev.filename || ev.kind || "input"}</b> `
        + `[${ev.status}${ev.confidence != null ? `, conf ${ev.confidence}` : ""}]<br>`
        + `<span>${(ev.preview || ev.error || "").replace(/</g, "&lt;")}</span>`;
      $("extracted").appendChild(d);
      break;
    }
    case "plan":
      addTrace("Plan: " + ev.plan.map((s) => s.tool).join(" → "), "font-medium");
      if (ev.estimate && ev.estimate.usd != null)
        $("cost").textContent = `Est. cost: $${ev.estimate.usd}`;
      break;
    case "trace":
      if (ev.type === "tool_call") addTrace(`▶ ${ev.tool}(${ev.args_summary || ""})`);
      else if (ev.type === "tool_result")
        addTrace(`✓ ${ev.tool} — ${ev.result_summary}`, "text-emerald-700");
      else if (ev.type === "error")
        addTrace(`✗ ${ev.tool} — ${ev.message}`, "text-red-600");
      break;
    case "clarification":
      bubble("agent", "❓ " + ev.question);
      break;
    case "final":
      getAnswer().textContent = ev.text;
      break;
    case "cost":
      $("cost").textContent =
        `Est: $${ev.estimate?.usd ?? "?"} · Actual: $${ev.actual_usd}`;
      break;
  }
}
```

- [ ] **Step 3: Run the server**

Run: `OPENAI_API_KEY=dummy uvicorn app.main:app --port 8000`
Then open `http://localhost:8000` — confirm the page loads with input + two side panels.

- [ ] **Step 4: Commit**

```bash
git add app/static
git commit -m "feat: chat UI with extracted-text and live trace panels"
```

---

### Task 15: Integration tests for the 5 sample cases

**Files:**
- Create: `tests/test_sample_cases.py`, `tests/fixtures/make_fixtures.py`
- Test: itself.

**Interfaces:**
- Consumes: `run_agent`, `ingest`, `registry`, `FakeLLMClient`. Uses generated fixtures (PDF via PyMuPDF in-test; audio/image mocked through the fake transcript/vision).
- Produces: one test per sample case (1–5) asserting the agent chains the right tools and returns the expected shape. LLM scripted via `FakeLLMClient`.

- [ ] **Step 1: Write the sample-case tests**

`tests/test_sample_cases.py`:
```python
import json
import fitz
from app.ingestion.runner import ingest
from app.agent.executor import run_agent
from app.tools.all_tools import registry
from app.config import Settings
from tests.fakes import FakeLLMClient, result


def _settings():
    return Settings(openai_api_key="x", max_iterations=8)


def _pdf(text):
    doc = fitz.open(); p = doc.new_page(); p.insert_text((72, 72), text)
    data = doc.tobytes(); doc.close(); return data


SUMMARY_JSON = json.dumps({"one_line": "A talk.", "bullets": ["a", "b", "c"],
                           "five_sentence": "S1. S2. S3. S4. S5."})


def test_case1_audio_transcribe_and_summary():
    plan = result(text=json.dumps({"needs_clarification": False, "clarifying_question": None,
        "plan": [{"tool": "transcribe_audio", "why": "stt"},
                 {"tool": "summarize", "why": "summarize"},
                 {"tool": "answer", "why": "respond"}]}))
    t_call = result(tool_calls=[{"id": "1", "name": "transcribe_audio",
                                 "arguments": {"artifact_id": None}}])
    s_call = result(tool_calls=[{"id": "2", "name": "summarize",
                                 "arguments": {"text": "lecture text"}}])
    a_call = result(tool_calls=[{"id": "3", "name": "answer",
                                 "arguments": {"text": "Summary + duration 300s"}}])
    llm = FakeLLMClient(responses=[plan, t_call, s_call, a_call],
                        transcript=("lecture text", 300.0))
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
    plan = result(text=json.dumps({"needs_clarification": False, "clarifying_question": None,
        "plan": [{"tool": "get_artifact_text", "why": "read"},
                 {"tool": "answer", "why": "respond"}]}))
    g_call = result(tool_calls=[{"id": "1", "name": "get_artifact_text",
                                 "arguments": {"artifact_id": "X"}}])
    a_call = result(tool_calls=[{"id": "2", "name": "answer",
                                 "arguments": {"text": "Action items: 1) ship 2) email"}}])
    llm = FakeLLMClient(responses=[plan, g_call, a_call])
    files = [("notes.pdf", "application/pdf",
              _pdf("Notes. Action items: ship build; email client."))]
    arts = ingest(files, "What are the action items?", llm, registry, _settings())
    g_call.tool_calls[0].arguments["artifact_id"] = list(arts)[1]
    out = run_agent(llm, registry, "What are the action items?", arts, _settings())
    assert "Action items" in out["text"]


def test_case3_image_code_explain():
    plan = result(text=json.dumps({"needs_clarification": False, "clarifying_question": None,
        "plan": [{"tool": "explain_code", "why": "explain"},
                 {"tool": "answer", "why": "respond"}]}))
    e_call = result(tool_calls=[{"id": "1", "name": "explain_code",
                                 "arguments": {"code": "for i in range(n): print(i)"}}])
    a_call = result(tool_calls=[{"id": "2", "name": "answer",
                                 "arguments": {"text": "Python loop, O(n), no bugs."}}])
    explain_json = json.dumps({"language": "python", "explanation": "loop",
                               "bugs": [], "time_complexity": "O(n)"})
    llm = FakeLLMClient(responses=[result(text="for i in range(n): print(i)"),  # ocr (vision)
                                   plan, e_call, result(text=explain_json), a_call])
    files = [("code.png", "image/png", b"\x89PNG\r\nfakeimg")]
    arts = ingest(files, "Explain", llm, registry, _settings())
    out = run_agent(llm, registry, "Explain", arts, _settings())
    assert "O(n)" in out["text"]


def test_case4_pdf_youtube_chain():
    plan = result(text=json.dumps({"needs_clarification": False, "clarifying_question": None,
        "plan": [{"tool": "get_artifact_text", "why": "read pdf"},
                 {"tool": "fetch_youtube_transcript", "why": "get transcript"},
                 {"tool": "summarize", "why": "summarize"},
                 {"tool": "answer", "why": "respond"}]}))
    g = result(tool_calls=[{"id": "1", "name": "get_artifact_text",
                            "arguments": {"artifact_id": "X"}}])
    y = result(tool_calls=[{"id": "2", "name": "fetch_youtube_transcript",
                            "arguments": {"url": "https://youtu.be/dQw4w9WgXcQ"}}])
    s = result(tool_calls=[{"id": "3", "name": "summarize",
                            "arguments": {"text": "video transcript"}}])
    a = result(tool_calls=[{"id": "4", "name": "answer",
                            "arguments": {"text": "1-line + bullets + 5 sentences"}}])
    llm = FakeLLMClient(responses=[plan, g, y, result(text=SUMMARY_JSON), s,
                                   result(text=SUMMARY_JSON), a])
    files = [("ref.pdf", "application/pdf",
              _pdf("See https://youtu.be/dQw4w9WgXcQ for the talk."))]
    arts = ingest(files, "Hit the YT URL in this PDF and summarize it", llm, registry,
                  _settings())
    g.tool_calls[0].arguments["artifact_id"] = list(arts)[1]
    out = run_agent(llm, registry, "Hit the YT URL in this PDF and summarize it",
                    arts, _settings())
    assert out["type"] == "final"
    tools_used = [e["tool"] for e in out["trace"] if e["type"] == "tool_call"]
    assert "fetch_youtube_transcript" in tools_used


def test_case5_audio_pdf_same_topic():
    plan = result(text=json.dumps({"needs_clarification": False, "clarifying_question": None,
        "plan": [{"tool": "transcribe_audio", "why": "stt"},
                 {"tool": "get_artifact_text", "why": "pdf"},
                 {"tool": "answer", "why": "compare"}]}))
    t = result(tool_calls=[{"id": "1", "name": "transcribe_audio",
                            "arguments": {"artifact_id": "A"}}])
    g = result(tool_calls=[{"id": "2", "name": "get_artifact_text",
                            "arguments": {"artifact_id": "P"}}])
    a = result(tool_calls=[{"id": "3", "name": "answer",
                            "arguments": {"text": "Yes, both discuss solar energy."}}])
    llm = FakeLLMClient(responses=[plan, t, g, a], transcript=("solar energy talk", 120.0))
    files = [("talk.mp3", "audio/mpeg", b"ID3"),
             ("doc.pdf", "application/pdf", _pdf("Solar energy report"))]
    arts = ingest(files, "Do the audio and document discuss the same topic?",
                  llm, registry, _settings())
    aid = [a2.id for a2 in arts.values() if a2.kind == "audio"][0]
    pid = [a2.id for a2 in arts.values() if a2.kind == "pdf"][0]
    t.tool_calls[0].arguments["artifact_id"] = aid
    g.tool_calls[0].arguments["artifact_id"] = pid
    out = run_agent(llm, registry, "Do the audio and document discuss the same topic?",
                    arts, _settings())
    assert "same topic" in out["text"] or "solar" in out["text"].lower()
```

- [ ] **Step 2: Run to verify (they should pass against the implemented agent)**

Run: `pytest tests/test_sample_cases.py -v`
Expected: PASS (all 5). If a case fails, fix the agent/tool wiring — not the assertion.

- [ ] **Step 3: Commit**

```bash
git add tests/test_sample_cases.py tests/fixtures
git commit -m "test: integration tests for the 5 sample cases"
```

---

### Task 16: Dockerfile, Render config, .dockerignore

**Files:**
- Create: `Dockerfile`, `.dockerignore`, `render.yaml`

**Interfaces:**
- Produces: a container that runs `uvicorn app.main:app` on `$PORT`; `render.yaml` declaring a Docker web service with `OPENAI_API_KEY` secret.

- [ ] **Step 1: Write the Dockerfile**

`Dockerfile`:
```dockerfile
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# PyMuPDF wheels are self-contained; build tools rarely needed, but keep libgl-free slim.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

- [ ] **Step 2: Write .dockerignore**

`.dockerignore`:
```
tests/
docs/
.git/
.venv/
__pycache__/
*.pyc
.env
.pytest_cache/
.ruff_cache/
```

- [ ] **Step 3: Write render.yaml**

`render.yaml`:
```yaml
services:
  - type: web
    name: multimodal-agent
    runtime: docker
    plan: free
    healthCheckPath: /healthz
    envVars:
      - key: OPENAI_API_KEY
        sync: false
      - key: OPENAI_MODEL
        value: gpt-4o
      - key: OPENAI_TRANSCRIBE_MODEL
        value: whisper-1
```

- [ ] **Step 4: Build and smoke-test the image locally**

Run:
```bash
docker build -t multimodal-agent .
docker run --rm -e OPENAI_API_KEY=dummy -p 8000:8000 multimodal-agent &
sleep 5 && curl -s localhost:8000/healthz && echo
docker stop $(docker ps -q --filter ancestor=multimodal-agent)
```
Expected: `{"status":"ok"}`.

- [ ] **Step 5: Commit**

```bash
git add Dockerfile .dockerignore render.yaml
git commit -m "build: Dockerfile + Render config"
```

---

### Task 17: Architecture diagram + README

**Files:**
- Create: `docs/architecture.md`, `README.md`

**Interfaces:**
- Produces: README with setup, env-var instructions, usage, design decisions, the architecture diagram, and a placeholder for the live URL; `docs/architecture.md` with the diagram (Mermaid + the ASCII version from the spec).

- [ ] **Step 1: Write docs/architecture.md**

Include the ASCII diagram from the spec plus a Mermaid `flowchart` showing: Browser → /api/chat → Ingestion → Agent Core (Planner, Executor) → Tool Registry → OpenAI, with the SSE event stream back to the browser. (Copy the ASCII diagram from `docs/superpowers/specs/2026-06-24-multimodal-agent-design.md` §3 and add a Mermaid version.)

- [ ] **Step 2: Write README.md**

README must contain these sections with real content:
- **Overview** — what the app does.
- **Architecture** — embed the diagram / link to `docs/architecture.md`.
- **Tools & tasks supported** — the 9 tools + the 8 required tasks.
- **Setup (local):**
  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  cp .env.example .env   # then put your real OPENAI_API_KEY in .env
  uvicorn app.main:app --reload --port 8000
  ```
- **Environment variables** — table of every var from `.env.example` with description.
- **Docker:**
  ```bash
  docker build -t multimodal-agent .
  docker run --rm -e OPENAI_API_KEY=sk-... -p 8000:8000 multimodal-agent
  ```
- **Deploy (Render)** — push to GitHub, New → Blueprint → select repo (`render.yaml`), set `OPENAI_API_KEY` secret, deploy; note the public URL.
- **Testing** — `pytest -q`; note live tests need a real key: `pytest -m live`.
- **Design decisions** — hybrid plan→execute→adapt; extraction-as-tools; manifest-not-full-text for token economy; in-memory conversation state; vision-based OCR (no Tesseract). 
- **Live URL** — `https://<your-app>.onrender.com` (fill in after deploy).

- [ ] **Step 3: Verify links and run final full check**

Run: `pytest -q && ruff check . && black --check .`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add README.md docs/architecture.md
git commit -m "docs: README + architecture diagram"
```

---

### Task 18: Deploy to Render and fill in the live URL

**Files:**
- Modify: `README.md` (insert real live URL)

- [ ] **Step 1: Push to GitHub** — create a repo, push `main`.
- [ ] **Step 2: Render Blueprint deploy** — New → Blueprint → pick the repo → it reads `render.yaml`. Set the `OPENAI_API_KEY` secret in the dashboard.
- [ ] **Step 3: Verify the live service** — `curl https://<app>.onrender.com/healthz` → `{"status":"ok"}`; open the URL and run Test Case 2 (PDF + "action items") end-to-end with a real key.
- [ ] **Step 4: Put the live URL in README** and commit.

```bash
git add README.md
git commit -m "docs: add live deployment URL"
```

---

## Self-Review

**Spec coverage:**
- Inputs (text/image/pdf/audio, multiple at once) → Tasks 3, 5, 12, 13/14. ✓
- Intent understanding / cross-input reference resolution → Tasks 10, 11 (planner + adaptive executor; YouTube-in-PDF is Task 15 case 4). ✓
- Mandatory follow-up question → planner `needs_clarification` + executor `clarify` (Tasks 10, 11). ✓
- 8 required tasks → tools in Tasks 5–7; exercised in Task 15. ✓
- Deployment (public URL, Dockerfile, env-var docs) → Tasks 16, 17, 18. ✓
- UI (one text box, multi-file upload, text-only output, extracted text shown, plan trace) → Task 14. ✓
- Deliverables (modular code, arch diagram, FastAPI+UI, Docker, live URL, tests, README) → Tasks 1–18. ✓
- Rubric: Correctness (5–7,15), Autonomy/Planning (10,11), Robustness (11,12 error paths), Explainability (9 trace + 14 panel), Code Quality (modular files, DI, lint, tests throughout), UX/Demo (14, README walkthrough). ✓
- Bonuses: cost estimator (8), streaming (13 SSE + 14), tool-call visualization (9 trace + 14 panel). ✓

**Placeholder scan:** No "TBD/implement later". Two annotated notes (re: `import re` placement in Task 6, `await_read` in Task 13) give explicit final-state instructions, not deferrals.

**Type consistency:** `ToolContext(artifacts, llm, emit)`, `ChatResult.text/.tool_calls/.usage`, `ToolCall.id/.name/.arguments`, `run_agent(...)` return dict keys (`type/text/question/trace/cost_usd/plan/estimate`), tool output keys (`text/confidence/duration_seconds`) are used consistently across Tasks 2–15. Tool names match between registry, planner, executor terminals, and sample tests.
