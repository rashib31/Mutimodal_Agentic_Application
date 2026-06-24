from __future__ import annotations
from app.tools.base import Tool, ToolContext


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def add(self, t: Tool) -> None:
        self._tools[t.name] = t

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def openai_schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]

    def names(self) -> list[str]:
        return list(self._tools)

    def cost_weight(self, name: str) -> float:
        return self._tools[name].cost_weight if name in self._tools else 0.0

    def run(self, name: str, args: dict, ctx: ToolContext) -> dict:
        return self.get(name).fn(ctx, **args)


def tool(reg: "ToolRegistry", *, name, description, parameters, cost_weight=0.0):
    def deco(fn):
        reg.add(
            Tool(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn,
                cost_weight=cost_weight,
            )
        )
        return fn

    return deco


registry = ToolRegistry()
