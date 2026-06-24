from __future__ import annotations
import io
import json
from dataclasses import dataclass, field

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class LLMClient:
    def __init__(self, client: OpenAI | None = None, model: str | None = None):
        s = get_settings()
        self._client = client or OpenAI(api_key=s.openai_api_key)
        self._model = model or s.openai_model
        self._transcribe_model = s.openai_transcribe_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def chat(self, messages, tools=None, stream=False, model=None) -> ChatResult:
        kwargs = {"model": model or self._model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments or "{}"),
                )
            )
        usage = (
            Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else Usage()
        )
        return ChatResult(text=msg.content or "", tool_calls=calls, usage=usage)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def vision(self, prompt: str, image_bytes: bytes, mime: str) -> ChatResult:
        import base64

        b64 = base64.b64encode(image_bytes).decode()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ]
        return self.chat(messages)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def transcribe(self, audio_bytes: bytes, filename: str) -> tuple[str, float]:
        buf = io.BytesIO(audio_bytes)
        buf.name = filename
        resp = self._client.audio.transcriptions.create(
            model=self._transcribe_model, file=buf, response_format="verbose_json"
        )
        return resp.text, float(getattr(resp, "duration", 0.0) or 0.0)
