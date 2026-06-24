from app.llm.openai_client import ChatResult, ToolCall, Usage


class FakeLLMClient:
    """Scriptable LLM double. `responses` is a list of ChatResult returned in order."""

    def __init__(self, responses=None, transcript=("fake transcript", 12.0)):
        self.responses = list(responses or [])
        self.calls = []
        self._transcript = transcript

    def chat(self, messages, tools=None, stream=False, model=None) -> ChatResult:
        self.calls.append({"messages": messages, "tools": tools})
        if self.responses:
            return self.responses.pop(0)
        return ChatResult(text="ok", usage=Usage(1, 1))

    def vision(self, prompt, image_bytes, mime) -> ChatResult:
        return self.chat([{"role": "user", "content": prompt}])

    def transcribe(self, audio_bytes, filename) -> tuple[str, float]:
        return self._transcript


def result(text="", tool_calls=None, pt=10, ct=10) -> ChatResult:
    return ChatResult(text=text,
                      tool_calls=[ToolCall(**c) for c in (tool_calls or [])],
                      usage=Usage(pt, ct))
