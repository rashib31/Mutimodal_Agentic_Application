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
    res = ctx.llm.chat(
        [
            {"role": "system", "content": system + " Respond with ONLY valid minified JSON."},
            {"role": "user", "content": user},
        ]
    )
    raw = res.text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{") :]
    return json.loads(raw[raw.find("{") : raw.rfind("}") + 1])


@tool(
    registry,
    name="summarize",
    description="Summarize text into a 1-line summary, exactly 3 bullets, and a 5-sentence summary.",
    parameters=_TEXT_PARAM,
    cost_weight=1.0,
)
def summarize(ctx, text):
    out = _json_chat(
        ctx,
        'Summarizer. Keys: "one_line" (string), "bullets" (array of EXACTLY 3 strings), '
        '"five_sentence" (string of exactly 5 sentences).',
        text,
    )
    out["bullets"] = (out.get("bullets") or [])[:3]
    return {
        "one_line": out.get("one_line", ""),
        "bullets": out["bullets"],
        "five_sentence": out.get("five_sentence", ""),
    }


@tool(
    registry,
    name="analyze_sentiment",
    description="Classify sentiment with a label, confidence (0-1), and one-line justification.",
    parameters=_TEXT_PARAM,
    cost_weight=1.0,
)
def analyze_sentiment(ctx, text):
    out = _json_chat(
        ctx,
        'Sentiment analyzer. Keys: "label" (positive|negative|neutral|mixed), '
        '"confidence" (number 0-1), "justification" (one sentence).',
        text,
    )
    return {
        "label": out.get("label", "neutral"),
        "confidence": float(out.get("confidence", 0.0)),
        "justification": out.get("justification", ""),
    }


@tool(
    registry,
    name="explain_code",
    description="Explain code: detect language, explain behavior, list bugs, give time complexity.",
    parameters=_CODE_PARAM,
    cost_weight=1.0,
)
def explain_code(ctx, code):
    out = _json_chat(
        ctx,
        'Code reviewer. Keys: "language" (string), "explanation" (string), '
        '"bugs" (array of strings, empty if none), "time_complexity" (Big-O string).',
        code,
    )
    return {
        "language": out.get("language", "unknown"),
        "explanation": out.get("explanation", ""),
        "bugs": out.get("bugs", []),
        "time_complexity": out.get("time_complexity", "unknown"),
    }
