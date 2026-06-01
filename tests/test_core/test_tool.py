"""Tests for the tool registry and execution protocol."""

import pytest

from agentkit.core.message import ToolCall
from agentkit.core.tool import Tool, ToolDefinition, ToolRegistry, _infer_parameters


class TestToolDefinition:
    def test_to_openai_format(self):
        td = ToolDefinition(
            name="search",
            description="Search the web",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        fmt = td.to_openai_format()
        assert fmt["type"] == "function"
        assert fmt["function"]["name"] == "search"
        assert fmt["function"]["description"] == "Search the web"
        assert "query" in fmt["function"]["parameters"]["properties"]


class TestTool:
    @pytest.mark.asyncio
    async def test_execute_sync_fn(self):
        def add(a: int, b: int) -> str:
            return str(a + b)

        tool = Tool(
            definition=ToolDefinition(name="add", description="Add two numbers"),
            execute_fn=add,
        )
        result = await tool.execute({"a": 2, "b": 3})
        assert result.content == "5"
        assert not result.is_error

    @pytest.mark.asyncio
    async def test_execute_async_fn(self):
        async def greet(name: str) -> str:
            return f"Hello, {name}!"

        tool = Tool(
            definition=ToolDefinition(name="greet", description="Greet someone"),
            execute_fn=greet,
        )
        result = await tool.execute({"name": "World"})
        assert result.content == "Hello, World!"

    @pytest.mark.asyncio
    async def test_execute_error(self):
        def fail() -> str:
            raise ValueError("something broke")

        tool = Tool(
            definition=ToolDefinition(name="fail", description="Always fails"),
            execute_fn=fail,
        )
        result = await tool.execute({})
        assert result.is_error
        assert "ValueError" in result.content


class TestToolRegistry:
    def test_register_decorator(self):
        registry = ToolRegistry()

        @registry.register(name="echo", description="Echo input")
        async def echo(text: str) -> str:
            return text

        assert "echo" in registry
        assert len(registry) == 1
        assert registry.names == ["echo"]

    def test_register_infers_name(self):
        registry = ToolRegistry()

        @registry.register(description="Say hello")
        async def hello(name: str) -> str:
            return f"hi {name}"

        assert "hello" in registry

    def test_add_tool(self):
        registry = ToolRegistry()
        tool = Tool(
            definition=ToolDefinition(name="test", description="A test tool"),
            execute_fn=lambda: "ok",
        )
        registry.add(tool)
        assert registry.get("test") is tool

    def test_remove(self):
        registry = ToolRegistry()

        @registry.register(name="temp", description="Temporary")
        async def temp() -> str:
            return "tmp"

        assert registry.remove("temp")
        assert "temp" not in registry
        assert not registry.remove("nonexistent")

    def test_to_openai_format(self):
        registry = ToolRegistry()

        @registry.register(name="calc", description="Calculate")
        async def calc(expression: str) -> str:
            return "42"

        fmt = registry.to_openai_format()
        assert len(fmt) == 1
        assert fmt[0]["function"]["name"] == "calc"

    @pytest.mark.asyncio
    async def test_execute(self):
        registry = ToolRegistry()

        @registry.register(name="upper", description="Uppercase")
        async def upper(text: str) -> str:
            return text.upper()

        tc = ToolCall(id="call_1", name="upper", arguments={"text": "hello"})
        result = await registry.execute(tc)
        assert result.content == "HELLO"
        assert result.tool_call_id == "call_1"

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self):
        registry = ToolRegistry()
        tc = ToolCall(id="call_1", name="nonexistent", arguments={})
        result = await registry.execute(tc)
        assert result.is_error
        assert "unknown tool" in result.content

    @pytest.mark.asyncio
    async def test_execute_many(self):
        registry = ToolRegistry()

        @registry.register(name="double", description="Double a number")
        async def double(n: int) -> str:
            return str(n * 2)

        calls = [
            ToolCall(id="c1", name="double", arguments={"n": 5}),
            ToolCall(id="c2", name="double", arguments={"n": 10}),
        ]
        results = await registry.execute_many(calls)
        assert len(results) == 2
        assert results[0].content == "10"
        assert results[1].content == "20"


class TestInferParameters:
    def test_basic_types(self):
        def fn(name: str, count: int, ratio: float, flag: bool) -> str:
            return ""

        schema = _infer_parameters(fn)
        assert schema["properties"]["name"]["type"] == "string"
        assert schema["properties"]["count"]["type"] == "integer"
        assert schema["properties"]["ratio"]["type"] == "number"
        assert schema["properties"]["flag"]["type"] == "boolean"
        assert set(schema["required"]) == {"name", "count", "ratio", "flag"}

    def test_optional_params(self):
        def fn(required: str, optional: str = "default") -> str:
            return ""

        schema = _infer_parameters(fn)
        assert schema["required"] == ["required"]

    def test_no_params(self):
        def fn() -> str:
            return ""

        schema = _infer_parameters(fn)
        assert schema["properties"] == {}
        assert "required" not in schema
