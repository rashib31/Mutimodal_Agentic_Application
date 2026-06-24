from app.tools.registry import ToolRegistry, tool
from app.tools.base import ToolContext


def test_register_and_run():
    reg = ToolRegistry()

    @tool(
        reg,
        name="echo",
        description="echo text",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    def echo(ctx, text):
        return {"echoed": text}

    schemas = reg.openai_schemas()
    assert schemas[0]["function"]["name"] == "echo"
    ctx = ToolContext(artifacts={}, llm=None, emit=lambda e: None)
    assert reg.run("echo", {"text": "hi"}, ctx) == {"echoed": "hi"}


def test_unknown_tool_raises():
    reg = ToolRegistry()
    try:
        reg.get("nope")
        assert False
    except KeyError:
        pass
