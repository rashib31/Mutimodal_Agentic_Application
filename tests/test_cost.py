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
