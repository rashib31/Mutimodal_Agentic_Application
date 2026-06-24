# Multimodal Agentic Application

A deployed FastAPI application that accepts **multiple input types simultaneously** (text, images, PDFs, audio), **autonomously infers user intent** across the combined context, and **executes the right task** — including multi-step queries that chain several tools in one request.

## Overview

This agent application demonstrates agentic reasoning with real-world robustness:

- **Multimodal ingestion**: Parse PDFs, OCR images, transcribe audio, fetch web pages and YouTube transcripts — all in one request
- **Intelligent planning**: A GPT-4o planner analyzes your query and input context, then creates a tool sequence before execution
- **Autonomous execution**: ReAct-style tool-calling loop that can adapt when results demand it (e.g., if a YouTube URL is found inside a PDF)
- **Explainability**: Full trace of every step (plan, tool calls, results) streamed to the UI via SSE
- **Cost visibility**: Pre-execution token/cost estimates and actual costs after completion
- **Live tool visualization**: Watch the agent work step-by-step in the trace panel

All final outputs are **text-only**, suitable for downstream processing.

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the full architecture diagram and design rationale.

**Quick overview:**

```
Browser (chat UI)
       ↓ (POST /api/chat + files, SSE response)
   FastAPI Backend
       ├─ Ingestion: extract content from all input types
       ├─ Planner: GPT-4o → tool sequence
       ├─ Executor: ReAct loop + tool calling
       └─ Tools: 9 extraction/reasoning tools
       ↓ (OpenAI GPT-4o, Whisper)
   Streaming results back to browser
```

## Tools & Tasks Supported

### 9 Core Tools

| Tool | Purpose |
|------|---------|
| **`parse_pdf`** | Extract text from PDF; vision OCR for scanned pages |
| **`ocr_image`** | OCR an image artifact, return cleaned text + confidence |
| **`transcribe_audio`** | Transcribe audio to text; return transcript + duration |
| **`fetch_youtube_transcript`** | Fetch YouTube video transcript by URL |
| **`fetch_url`** | Fetch and extract readable text from a web page |
| **`summarize`** | 1-line summary + 3 bullet points + 5-sentence summary |
| **`analyze_sentiment`** | Sentiment label (positive/negative/neutral/mixed) + confidence |
| **`explain_code`** | Language detection, explanation, bug detection, time complexity |
| **`get_artifact_text`** | Retrieve full extracted text of an artifact by ID |

### 8 Supported Task Types

1. **Audio transcription & summarization** — transcribe lecture → 1-line, bullets, full summary
2. **PDF analysis** — extract action items, extract key points, answer questions
3. **Code review** — explain code snippet, detect bugs, analyze complexity
4. **Multi-source analysis** — combine PDF + audio + images → comparative analysis
5. **Web research** — fetch URL + YouTube transcript → summarize both
6. **Sentiment analysis** — analyze text, code comments, or transcribed speech
7. **Information extraction** — pull facts from multiple files and sources
8. **Clarification handling** — when intent is ambiguous, the agent asks a single follow-up before proceeding

## Setup (Local)

### Prerequisites
- Python 3.11+
- pip
- OpenAI API key (for GPT-4o and Whisper)

### Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-...
```

### Run Locally

```bash
# Start the server
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

## Environment Variables

All variables are read from `.env` at startup.

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | _(required)_ | Your OpenAI API key (sk-...) |
| `OPENAI_MODEL` | `gpt-4o` | Model for reasoning and vision tasks |
| `OPENAI_TRANSCRIBE_MODEL` | `whisper-1` | Model for audio transcription |
| `MAX_ITERATIONS` | `10` | Hard cap on agent tool-calling loop iterations |
| `MAX_FILE_MB` | `25` | Maximum file size in megabytes |

### Example .env
```
OPENAI_API_KEY=sk-proj-abc123def456ghi789...
OPENAI_MODEL=gpt-4o
OPENAI_TRANSCRIBE_MODEL=whisper-1
MAX_ITERATIONS=10
MAX_FILE_MB=25
```

## Docker

### Build

```bash
docker build -t multimodal-agent .
```

### Run

```bash
docker run --rm \
  -e OPENAI_API_KEY=sk-your-key-here \
  -e OPENAI_MODEL=gpt-4o \
  -e OPENAI_TRANSCRIBE_MODEL=whisper-1 \
  -p 8000:8000 \
  multimodal-agent
```

The app will be available at http://localhost:8000.

## Deploy (Render)

### Steps

1. **Push to GitHub**
   ```bash
   git push origin feat/multimodal-agent
   ```

2. **Create Blueprint Deployment on Render**
   - Go to https://dashboard.render.com/
   - Click "New" → "Blueprint"
   - Select your repository
   - Render automatically detects `render.yaml` and configures the service

3. **Set the Secret**
   - In the Render dashboard, add an environment variable:
     - **Key**: `OPENAI_API_KEY`
     - **Value**: Your OpenAI API key
     - **Secret**: Yes (encrypted)

4. **Deploy**
   - Click "Create Blueprint" → deployment starts automatically
   - Wait ~5 minutes for the container to build and deploy

5. **Get Your Public URL**
   - Once deployment succeeds, Render provides a public URL: `https://<your-app-name>.onrender.com`
   - Share this URL — it's your live agent!

### render.yaml Configuration
The `render.yaml` file specifies:
- **Service**: web (FastAPI)
- **Runtime**: Docker
- **Health check**: `/healthz`
- **Environment**: `OPENAI_MODEL`, `OPENAI_TRANSCRIBE_MODEL` pre-configured; `OPENAI_API_KEY` as a secret

**Note**: Free-tier instances spin down after 15 minutes of inactivity; first request after spin-down takes ~30 seconds.

## Testing

### Run All Tests
```bash
pytest -q
```
Expected: **34 tests passing** (unit + integration), hermetic (mocked OpenAI).

### Run Live Tests (Requires Real Key)
```bash
pytest -m live
```
These tests use a real OpenAI API key to verify end-to-end behavior.

### Run Lint Checks
```bash
ruff check .
black --check .
```

## Design Decisions

### 1. Hybrid Plan → Execute → Adapt
- A **single planner call** to GPT-4o creates a tool sequence upfront
- The **executor** then runs a ReAct loop and can deviate from the plan when results change the situation
- **Why**: Fast planning (1 LLM call) + flexibility (adapt if tool outcomes surprise)

### 2. Extraction-as-Tools
- Every extraction (PDF, OCR, audio, URL, YouTube) is a callable tool
- Ingestion uses the same tools, ensuring consistency
- **Why**: Single code path, extraction always visible in the trace, agent can re-invoke if needed

### 3. Manifest-Not-Full-Text for Token Economy
- Agent receives a **manifest** (filename, kind, preview) instead of full text for large files
- Full text retrieved on-demand via `get_artifact_text`
- **Why**: Keeps prompt tokens low for large PDFs/audio; faster planning step

### 4. In-Memory Conversation State
- Conversation state stored in memory (no database), keyed by `conversation_id`
- **Why**: Simple, fast; ideal for demos; resets gracefully on redeploy

### 5. Vision-Based OCR (No Tesseract)
- Use GPT-4o vision to OCR scanned PDFs and images
- Avoid separate OCR engine → fewer system dependencies
- **Why**: High accuracy, confidence scores built-in, smaller container

### 6. SSE Streaming + Trace for Explainability
- SSE event streaming: plan, per-tool trace events, and the final result stream live to the chat UI over Server-Sent Events
- SSE events: `extracted`, `plan`, `trace`, `final`, `clarification`, `cost`, `done`
- The final answer is emitted as a single `final` event (not token-by-token)
- Frontend displays a live trace panel showing what the agent is doing
- **Why**: Full transparency; users understand *why* the answer was produced

## File Structure

```
.
├── app/
│   ├── main.py               # FastAPI app, SSE, static mount
│   ├── config.py             # Pydantic settings (env vars)
│   ├── api/
│   │   └── chat.py           # /api/chat endpoint + SSE serialization
│   ├── ingestion/
│   │   ├── runner.py         # Ingestion pipeline
│   │   ├── artifact.py       # InputArtifact model
│   │   └── detect.py         # MIME type + extension detection
│   ├── tools/
│   │   ├── registry.py       # Tool registry + registry decorator
│   │   ├── base.py           # Tool base class + context
│   │   ├── extract.py        # parse_pdf, ocr_image, transcribe_audio, get_artifact_text
│   │   ├── fetch.py          # fetch_youtube_transcript, fetch_url
│   │   ├── reason.py         # summarize, analyze_sentiment, explain_code
│   │   └── all_tools.py      # Import all tool modules
│   ├── agent/
│   │   ├── planner.py        # Planner: query → plan
│   │   ├── executor.py       # Executor: ReAct loop
│   │   ├── trace.py          # Trace event recording
│   │   └── cost.py           # Token cost estimation
│   ├── llm/
│   │   └── openai_client.py  # Thin OpenAI wrapper (mockable)
│   └── static/
│       ├── index.html        # Chat UI
│       ├── app.js            # Vanilla JS frontend logic
│       └── styles.css        # Tailwind styling (CDN)
├── tests/
│   ├── test_*.py             # Unit + integration tests
│   ├── fixtures/             # Sample files (PDF, audio, images)
│   └── fakes.py              # FakeLLMClient for mocking
├── docs/
│   └── architecture.md       # Architecture diagram + design rationale
├── Dockerfile                # Python 3.12-slim, uvicorn CMD
├── render.yaml               # Render Blueprint config
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
└── README.md                 # This file
```

## Development

### Install Dev Dependencies
```bash
pip install -r requirements.txt
```

### Code Quality
```bash
# Lint
ruff check .

# Format
black app/ tests/

# Type hints (if using pyright/mypy)
# pyright app/ tests/
```

### Adding a New Tool
1. Create a function in `app/tools/reason.py`, `app/tools/extract.py`, or `app/tools/fetch.py`
2. Decorate it with `@tool(registry, name=..., description=..., parameters=..., cost_weight=...)`
3. Import in `app/tools/all_tools.py`
4. Add unit tests to `tests/`
5. Update the Tools table in this README

## Common Issues

### "OPENAI_API_KEY not set"
Make sure you've created `.env` and added your key:
```bash
cp .env.example .env
# Edit .env with your actual key
```

### File size error
Increase `MAX_FILE_MB` in `.env`:
```
MAX_FILE_MB=50
```

### Audio transcription too slow
- Whisper on CPU can take 1-2 minutes for 10-minute audio
- On Render, transcription may timeout if the file is very large
- Recommended: audio ≤ 30 MB, < 1 hour duration

### "Too many clarifications" or infinite loop
The executor has a hard cap: `MAX_ITERATIONS=10` prevents loops. If you hit it, the agent returns its best effort so far.

## Monitoring & Debugging

### View Logs (Render)
In the Render dashboard, select your service → "Logs" to see live output and errors.

### Check Health
```bash
curl http://localhost:8000/healthz
```
Expected: `{"status": "ok"}`

### Trace Events
Every request emits SSE events. The frontend logs them to the browser console; curl users can see them:
```bash
curl -X POST http://localhost:8000/api/chat \
  -F "query=Summarize this PDF" \
  -F "files=@example.pdf"
```

## Performance & Cost

### Pre-execution Cost Estimate
The planner computes an estimated cost (tokens × model prices) before execution. The UI displays this estimate.

### Actual Cost
After execution, the trace includes actual tokens used by each tool call. Total cost is shown to the user.

### Token Limits
- Planning step: ~500–1000 tokens
- Per tool call: 100–5000 tokens depending on the tool
- Final answer: ~200–1000 tokens
- **Total per request**: typically 1000–10,000 tokens, varies by input size

### Cost Optimization
- Use `manifest` approach (enabled by default) to avoid dumping full text into every planning call
- Keep queries focused to reduce planning iterations
- Reuse conversation state for follow-up questions

## Support

- **API docs**: http://localhost:8000/docs (Swagger UI, if enabled)
- **Health check**: `GET /healthz`
- **Main endpoint**: `POST /api/chat`

## License

_(Add your license here, e.g., MIT)_

---

**Live URL:** _(fill in after Render deploy)_

Example: `https://multimodal-agent-demo.onrender.com`
