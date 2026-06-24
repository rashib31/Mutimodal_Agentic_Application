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
        lines.append(
            f"- id={a.id} kind={a.kind} filename={a.filename!r} " f"preview={a.preview(200)!r}"
        )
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
        for s in registry.openai_schemas()
    )
    user = (
        f"USER QUERY:\n{query}\n\nATTACHED ARTIFACTS:\n{build_manifest(artifacts)}\n\n"
        f"AVAILABLE TOOLS:\n{tool_lines}\n\nAlso available terminal tools: "
        f"answer (final text), clarify (ask a question)."
    )
    res = llm.chat(
        [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}], model=model
    )
    raw = res.text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
    data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    return PlanResult(
        needs_clarification=bool(data.get("needs_clarification")),
        clarifying_question=data.get("clarifying_question"),
        plan=data.get("plan") or [],
    )
