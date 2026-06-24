from __future__ import annotations
import json
import time

from app.agent.cost import estimate_plan_cost, usage_cost
from app.agent.planner import make_plan, build_manifest
from app.agent.trace import Tracer
from app.tools.base import ToolContext

_TERMINALS = {
    "answer": {
        "type": "function",
        "function": {
            "name": "answer",
            "description": "Return the final text answer to the user.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    "clarify": {
        "type": "function",
        "function": {
            "name": "clarify",
            "description": "Ask the user one short clarifying question.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
        },
    },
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
        return {
            "type": "clarification",
            "question": pr.clarifying_question,
            "trace": tracer.events,
            "cost_usd": 0.0,
            "plan": pr.plan,
            "estimate": estimate,
        }

    tracer.plan(pr.plan, estimate)
    schemas = registry.openai_schemas() + list(_TERMINALS.values())
    ctx = ToolContext(artifacts=artifacts, llm=llm, emit=tracer._emit)

    messages = [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": f"QUERY:\n{query}\n\nARTIFACTS:\n{build_manifest(artifacts)}\n\n"
            f"PLAN:\n{json.dumps(pr.plan)}",
        },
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
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                ],
            }
        )

        if call.name == "answer":
            text = call.arguments.get("text", "")
            tracer.final(text)
            return _final(text, tracer, total_cost, pr.plan, estimate)
        if call.name == "clarify":
            q = call.arguments.get("question", "")
            tracer.clarification(q)
            return {
                "type": "clarification",
                "question": q,
                "trace": tracer.events,
                "cost_usd": round(total_cost, 5),
                "plan": pr.plan,
                "estimate": estimate,
            }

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
    return _final(
        "Reached step limit before completing the task.", tracer, total_cost, pr.plan, estimate
    )


def _final(text, tracer, cost, plan, estimate):
    return {
        "type": "final",
        "text": text,
        "trace": tracer.events,
        "cost_usd": round(cost, 5),
        "plan": plan,
        "estimate": estimate,
    }
