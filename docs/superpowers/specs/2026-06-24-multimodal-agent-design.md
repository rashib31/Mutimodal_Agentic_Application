# Multimodal Agentic Application — Design Spec

**Date:** 2026-06-24
**Status:** Approved (pending written-spec review)
**Deadline:** 48 hours from assignment

## 1. Goal

Build a deployed, agentic application that accepts multiple input types simultaneously
(text, images, PDFs, audio), extracts their content, infers the user's goal across the
combined context, and autonomously executes the correct task — including multi-step
queries that chain several tools in one request. When intent is ambiguous, the agent asks
a single clarifying follow-up before acting. **All final outputs are text-only.**

Target: ≥ 75/100 on the rubric (Correctness 30, Autonomy & Planning 20, Robustness 15,
Explainability 10, Code Quality & Modularity 10, UX & Demo 10), plus all three bonuses.

## 2. Stack Decisions

| Concern | Choice | Rationale |
|---|---|---|
| Reasoning / agent core | OpenAI GPT‑4o (function calling) | Only provider with keys available; strong tool-calling + vision |
| Image OCR | GPT‑4o vision | No extra OCR engine to deploy; high quality + confidence estimate |
| PDF | PyMuPDF text extract → GPT‑4o vision fallback for scanned/empty pages | Handles both born-digital and scanned PDFs |
| Audio STT | OpenAI Whisper (`whisper-1` / `gpt-4o-transcribe`) | Same provider; high-quality transcription + duration |
| YouTube | `youtube-transcript-api` (fallback message on failure) | No API key needed |
| URL fetch | httpx + readability extraction | For cross-input reference resolution |
| Frontend | Static HTML + vanilla JS + Tailwind (CDN), served by FastAPI | One container, fastest to ship, full layout control |
| Deployment | Render via Docker (`render.yaml`) | Simple public URL + secret env management |

**Assumed defaults (approved):** in-memory conversation state (no DB; resets on redeploy);
GPT‑4o default model, configurable via env; no auth (demo) with a lightweight rate-guard.

## 3. Architecture Overview

```
                          ┌─────────────────────────────────────────┐
  Browser (chat UI)       │              FastAPI Backend             │
  ┌──────────────┐  POST  │                                          │
  │ query + files│ ─────► │  /api/chat (multipart, SSE response)     │
  │ trace panel  │ ◄───── │      │                                   │
  │ extracted    │  SSE   │      ▼                                   │
  │ result panel │        │  ┌────────────┐   raw text per input     │
  └──────────────┘        │  │ Ingestion  │──────────┐               │
                          │  │  pipeline  │          ▼               │
                          │  └────────────┘   ┌──────────────┐       │
                          │                   │  Agent Core   │       │
                          │   plan ◄───────── │  1 Planner    │       │
                          │   trace events ◄──│  2 Executor   │       │
                          │                   └──────┬────────┘       │
                          │                   ┌──────▼────────┐       │
                          │                   │ Tool Registry │       │
                          │                   └───────────────┘       │
                          │   OpenAI (GPT-4o, Whisper) ◄── all LLM/STT│
                          └─────────────────────────────────────────┘
```

**Flow:** Upload → Ingestion extracts content from every file (surfaced in the
extracted-text panel) → Agent Core plans, then runs a tool-calling loop emitting trace
events over SSE → final text-only answer streamed to the result panel.

## 4. Components

### 4.1 Ingestion Pipeline (`app/ingestion/`)
- Normalizes each input into
  `InputArtifact { id, kind, filename, raw_text, metadata, extraction_confidence, status }`.
- Type detection by MIME **and** extension (don't trust extension alone).
- Ingestion calls the **same extraction tools** the agent can call → one code path,
  extraction always visible in the trace.
- The agent receives a **manifest** (filename, kind, short content preview) instead of full
  text dumped into the prompt; full text retrieved on demand via `get_artifact_text`
  (keeps token cost low for large PDFs/audio).
- Plain text input is itself an artifact (`kind=text`).

### 4.2 Tool Registry (`app/tools/`)
Each tool = Python function + JSON schema + cost-weight metadata, auto-registered.

| Tool | Purpose |
|---|---|
| `parse_pdf` | PyMuPDF text; per-page vision OCR fallback when a page has ~no text |
| `ocr_image` | GPT‑4o vision → cleaned transcript + confidence |
| `transcribe_audio` | Whisper → transcript + duration; cleanup pass |
| `fetch_youtube_transcript` | `youtube-transcript-api`; fallback message if unavailable |
| `fetch_url` | httpx + readability extraction of page text |
| `summarize` | 1-line summary + 3 bullets + 5-sentence summary |
| `analyze_sentiment` | label + confidence + one-line justification |
| `explain_code` | language detect + explanation + bug warnings + time complexity |
| `get_artifact_text` | retrieve full extracted text of an artifact by id |
| `answer` / `clarify` | terminal actions: final text answer OR a follow-up question |

### 4.3 Agent Core (`app/agent/`) — Hybrid plan → execute → adapt
- **Planner** (`planner.py`): one GPT‑4o call given query + artifact manifest + tool catalog
  → `{ needs_clarification, clarifying_question?, plan: [{tool, why}] }`.
  If `needs_clarification`, stop and ask (mandatory follow-up rule).
- **Executor** (`executor.py`): ReAct tool-calling loop seeded with the plan. Each iteration
  the model picks a tool (or `answer`/`clarify`); we run it, append the result, emit a
  `trace_event`. The model may deviate from the plan when a result demands it (e.g. no
  YouTube URL actually present). **Hard iteration cap (10)** to prevent loops.
- **Trace** (`trace.py`): structured events
  `{step, type: plan|tool_call|tool_result|clarification|final, tool, args_summary,
  result_summary, tokens, cost, duration}` streamed to the UI and included in the final
  payload.
- Clarification is allowed **mid-run**, not only at plan time.

### 4.4 API (`app/main.py`, `app/api/`)
- `POST /api/chat` — multipart (text + `files[]` + optional `conversation_id`). Responds via
  **SSE**: events `extracted`, `plan`, `trace`, `final`, `clarification`, `cost`, `done`.
  The final answer is emitted as a single `final` event (not token-by-token).
- Conversation state in memory keyed by `conversation_id` so a follow-up answer continues
  the same run.
- `GET /healthz`. Static UI served at `/`.

### 4.5 Frontend (`app/static/`)
Single page, Tailwind (CDN), vanilla JS:
- Chat thread; text input + multi-file upload (image/pdf/audio, multiple at once).
- **Extracted-text panel** per artifact (with confidence).
- **Plan & live tool-trace panel** — steps light up as they run (tool-visualization bonus).
- Answer delivered via a single `final` SSE event into the answer bubble; **estimated cost shown before execution**,
  actual cost after.

## 5. Robustness (15 pts)
- Per-tool **retry with backoff** (tenacity) for transient OpenAI/network errors.
- **Partial results:** a failed tool emits an error trace event; the agent continues and
  reports what it could accomplish (graceful degradation).
- File guards: size limits, unsupported type → clear message, corrupt PDF/audio handled.
- Whisper size/duration limits handled (reject or note oversized audio).
- Global request timeout + executor iteration cap.

## 6. Project Structure (Code Quality — 10 pts)

```
app/
  main.py            # FastAPI app, SSE, static mount
  config.py          # pydantic-settings env vars (OPENAI_API_KEY, model names)
  api/chat.py        # endpoint + SSE serialization
  ingestion/         # type detection, artifact model
  tools/             # one module per tool + registry.py
  agent/             # planner.py, executor.py, trace.py, cost.py
  llm/openai_client.py  # thin wrapper (DI-friendly, mockable)
  static/            # index.html, app.js, styles
tests/               # unit + the 5 sample-case integration tests
Dockerfile  render.yaml  requirements.txt  .env.example  README.md
docs/architecture.md
```
Dependency injection via FastAPI `Depends` for the LLM client → tools/agent unit-testable
with a mocked client.

## 7. Testing (`tests/`)
- **Unit:** each tool (mocked OpenAI); planner output parsing; trace serialization; cost calc.
- **Integration:** the 5 sample test cases as automated tests with small fixture files:
  1. Audio (≈5 min) → transcript + 1-line/3-bullet/5-sentence summary + duration.
  2. 3-page PDF meeting notes + "What are the action items?" → action items only.
  3. Image of a code snippet + "Explain" → language detect + explanation + bug warnings.
  4. PDF containing a YouTube URL + "summarize the YT URL in this PDF" → extract → detect
     URL → fetch transcript → 3-format summary, no user prompting between steps.
  5. Audio + PDF + "Do they discuss the same topic?" → transcribe + parse → comparative
     analysis.
  LLM mocked for deterministic CI; optional `--live` marker for real-key runs.
- Lint: ruff + black.

## 8. Deployment
- **Dockerfile**: `python:3.12-slim` + system deps for PyMuPDF (no Tesseract — OCR is
  vision-based).
- **render.yaml**: web service, Docker env, `OPENAI_API_KEY` as a secret.
- `.env.example` documents all env vars.
- **README**: setup, usage, design decisions, env-var instructions, architecture diagram,
  live URL.

## 9. Bonuses (all three)
- **Cost estimator:** planner step-weights × model token prices → pre-execution estimate in UI.
- **Streaming:** SSE event streaming: plan, per-tool trace events, and the final result stream live to the chat UI over Server-Sent Events.
- **Tool-call visualization:** live trace panel as an ordered, status-colored step list.

## 10. Out of Scope (YAGNI)
- Persistent database / user accounts / auth beyond a lightweight rate-guard.
- Non-text final outputs (rubric requires text-only).
- Multi-tenant scaling concerns beyond a single demo instance.
