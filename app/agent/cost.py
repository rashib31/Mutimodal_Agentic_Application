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
