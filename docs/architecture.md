# Architecture

## Overview

The Multimodal Agent is a FastAPI-based agentic application that processes multiple input types (text, images, PDFs, audio) simultaneously, extracts their content, infers the user's intent, and autonomously executes the appropriate tasks. It streams results back to the browser in real-time via Server-Sent Events (SSE).

## ASCII Diagram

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

**Flow:**
1. User uploads files and a query via the browser
2. **Ingestion pipeline** extracts content from each input (text, image, PDF, audio)
3. **Agent Core** plans the approach, then executes a tool-calling loop
4. **Tool Registry** runs extraction, reasoning, and fetch tools
5. **OpenAI APIs** power vision OCR, code reasoning, summarization, and transcription
6. SSE events stream progress and the final answer back to the browser

## Mermaid Flowchart

```mermaid
flowchart TD
    Browser["🌐 Browser<br/>Chat UI"]
    Query["POST /api/chat<br/>query + files"]
    Ingest["📥 Ingestion<br/>Type Detection &<br/>Extraction"]
    Manifest["📋 Artifact Manifest<br/>filename, kind,<br/>preview text"]
    Planner["🧠 Planner<br/>GPT-4o Call<br/>→ Plan + Clarification Check"]
    Plan["📝 Plan JSON<br/>tool sequence"]
    Executor["⚙️ Executor<br/>ReAct Loop<br/>Tool Calls & Results"]
    Tools["🛠️ Tool Registry<br/>parse_pdf, ocr_image,<br/>transcribe_audio,<br/>fetch_youtube_transcript,<br/>fetch_url, summarize,<br/>analyze_sentiment,<br/>explain_code,<br/>get_artifact_text"]
    OpenAI["🔌 OpenAI APIs<br/>GPT-4o, Whisper,<br/>Vision"]
    Trace["📊 Trace Events<br/>plan, tool_call,<br/>tool_result, final"]
    SSE["📡 SSE Stream<br/>to Browser"]
    Result["✅ Final Answer<br/>Text-only Result"]
    
    Browser -->|user input| Query
    Query --> Ingest
    Ingest --> Manifest
    Manifest --> Planner
    Planner --> Plan
    Plan --> Executor
    Executor -->|iterate| Tools
    Tools -->|call| OpenAI
    OpenAI -->|result| Executor
    Executor -->|emit| Trace
    Trace --> SSE
    Executor -->|final| Result
    Result --> SSE
    SSE -->|stream| Browser
```

## Key Design Decisions

### 1. Hybrid Plan → Execute → Adapt
- **Planner** (`app/agent/planner.py`): Single GPT-4o call to produce a plan (list of tools) given the query and artifact manifest
- **Executor** (`app/agent/executor.py`): ReAct-style tool-calling loop that can deviate from the plan when results demand it
- **Benefit**: Faster initial planning + flexibility to handle unexpected tool outcomes

### 2. Extraction-as-Tools
- Every extraction capability (PDF parsing, OCR, transcription, URL fetching, YouTube transcripts) is a callable tool
- The ingestion pipeline uses the same tools as the agent, ensuring consistency and visibility in the trace
- **Benefit**: Single code path, extraction always auditable

### 3. Manifest-Not-Full-Text for Token Economy
- Agent receives a **manifest** (filename, kind, short preview) instead of full text
- Full text retrieved on-demand via `get_artifact_text` tool
- **Benefit**: Keeps token count low for large PDFs and audio transcripts; faster planning step

### 4. In-Memory Conversation State
- Conversation state stored in memory, keyed by `conversation_id`
- Follow-up messages continue the same run without re-extraction
- **Benefit**: Simple, fast; demo-friendly (no database overhead)

### 5. Vision-Based OCR (No Tesseract)
- Use GPT-4o vision for OCR instead of a separate OCR engine
- Applied to scanned PDF pages (detected by low text layer count) and image inputs
- **Benefit**: High accuracy, confidence scores, no additional system dependencies

### 6. SSE Streaming + Trace for Explainability
- All intermediate steps (plan, tool calls, results) emitted as SSE events: `extracted`, `plan`, `trace`, `final`, `clarification`, `cost`, `done`
- The final answer is emitted as a single `final` event (not token-by-token)
- Frontend displays live trace panel with step-by-step progress
- **Benefit**: Full visibility into agent reasoning; users understand *why* the result was produced

## Tools & Capabilities

### Extraction Tools
- **`parse_pdf`** — Extract text from PDF; vision OCR for scanned pages
- **`ocr_image`** — OCR an image artifact
- **`transcribe_audio`** — Transcribe audio to text with duration
- **`get_artifact_text`** — Retrieve full extracted text of an artifact by ID

### Fetch Tools
- **`fetch_youtube_transcript`** — Fetch YouTube video transcript
- **`fetch_url`** — Fetch and extract readable text from a web page

### Reasoning Tools
- **`summarize`** — 1-line summary + 3 bullets + 5-sentence summary
- **`analyze_sentiment`** — Label (positive/negative/neutral/mixed) + confidence + justification
- **`explain_code`** — Language detection, explanation, bug detection, time complexity

### Terminal Actions
- **`answer`** — Return final text-only answer
- **`clarify`** — Ask a single clarifying follow-up question (allowed at plan time or mid-run)

## Request → Response Flow

1. **POST /api/chat** with multipart data (text, files[], optional conversation_id)
2. Ingestion extracts content → emits `extracted` event (per artifact)
3. Planner creates a plan → emits `plan` event
4. Executor runs tool loop:
   - Each tool call → `trace` event
   - Tool result → `trace` event
   - Optional clarification → user must respond
5. Final answer → `final` event + `done` event
6. Browser displays extracted text, trace, and result in real-time

## Security & Limits

- **File size limit**: 25 MB (configurable `MAX_FILE_MB`)
- **Iteration cap**: Hard limit of 10 iterations to prevent infinite loops
- **Timeout**: Global request timeout via FastAPI
- **Graceful degradation**: Failed tools emit error trace events; agent continues with available information
