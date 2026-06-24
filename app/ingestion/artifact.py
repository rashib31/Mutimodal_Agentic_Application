from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class InputArtifact:
    id: str
    kind: str
    filename: str
    raw_text: str = ""
    metadata: dict = field(default_factory=dict)
    extraction_confidence: float | None = None
    status: str = "pending"
    error: str | None = None

    def preview(self, n: int = 400) -> str:
        t = self.raw_text.strip()
        return t if len(t) <= n else t[:n] + "…"
