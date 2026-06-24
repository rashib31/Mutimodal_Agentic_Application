from app.llm.openai_client import ChatResult, ToolCall, Usage


def test_chatresult_shape():
    r = ChatResult(
        text="hi",
        tool_calls=[ToolCall(id="1", name="t", arguments={"a": 1})],
        usage=Usage(prompt_tokens=10, completion_tokens=5),
    )
    assert r.text == "hi"
    assert r.tool_calls[0].name == "t"
    assert r.usage.prompt_tokens == 10
