from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolContext:
    artifacts: dict
    llm: object
    emit: Callable[[dict], None]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]
    cost_weight: float = 0.0
