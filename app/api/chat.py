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
async def chat(
    text: str = Form(""),
    conversation_id: str = Form(""),
    files: list[UploadFile] = File(default=[]),
    llm=Depends(get_llm),
):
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
                q.put(
                    {
                        "type": "_result",
                        "result": {
                            "type": "final",
                            "text": f"Error: {e}",
                            "trace": [],
                            "cost_usd": 0.0,
                            "estimate": {},
                        },
                    }
                )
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
            yield _sse(
                "cost",
                {"estimate": final.get("estimate", {}), "actual_usd": final.get("cost_usd", 0.0)},
            )
        yield _sse("done", {})

    return StreamingResponse(generate(), media_type="text/event-stream")


def await_read(f: UploadFile) -> bytes:
    """Read an UploadFile synchronously (SpooledTemporaryFile under the hood)."""
    f.file.seek(0)
    return f.file.read()
