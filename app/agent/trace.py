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
        self._add(
            {"step": step, "type": "tool_call", "tool": tool, "args_summary": summarize_args(args)}
        )

    def tool_result(self, step, tool, summary, tokens=0, usd=0.0, duration=0.0):
        self._add(
            {
                "step": step,
                "type": "tool_result",
                "tool": tool,
                "result_summary": summary,
                "tokens": tokens,
                "usd": round(usd, 5),
                "duration": round(duration, 3),
            }
        )

    def clarification(self, question):
        self._add({"step": -1, "type": "clarification", "question": question})

    def error(self, step, tool, message):
        self._add({"step": step, "type": "error", "tool": tool, "message": message})

    def final(self, text):
        self._add({"step": 99, "type": "final", "text": text})
