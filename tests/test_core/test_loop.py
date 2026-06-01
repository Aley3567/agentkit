"""Tests for the agentic loop."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from agentkit.core.llm import LLMClient, LLMResponse
from agentkit.core.loop import Agent, AgentLoop, LoopConfig, StopReason
from agentkit.core.message import Message, ToolCall
from agentkit.core.tool import ToolRegistry


def _make_text_response(content: str) -> LLMResponse:
    return LLMResponse(message=Message.assistant(content=content))


def _make_tool_response(tool_calls: list[ToolCall]) -> LLMResponse:
    return LLMResponse(message=Message.assistant(content=None, tool_calls=tool_calls))


class TestAgentLoop:
    @pytest.mark.asyncio
    async def test_simple_text_response(self):
        """LLM responds with text only -> loop stops naturally after 1 step."""
        llm = LLMClient()
        llm.complete = AsyncMock(return_value=_make_text_response("Hello!"))

        loop = AgentLoop(llm=llm)
        result = await loop.run("Hi")

        assert result.stop_reason == StopReason.NATURAL
        assert result.steps == 1
        assert result.final_response == "Hello!"

    @pytest.mark.asyncio
    async def test_tool_call_then_response(self):
        """LLM calls a tool, gets result, then responds with text."""
        registry = ToolRegistry()

        @registry.register(name="add", description="Add numbers")
        async def add(a: int, b: int) -> str:
            return str(a + b)

        tc = ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3})

        llm = LLMClient()
        llm.complete = AsyncMock(
            side_effect=[
                _make_tool_response([tc]),
                _make_text_response("The answer is 5."),
            ]
        )

        loop = AgentLoop(llm=llm, tools=registry)
        result = await loop.run("What is 2 + 3?")

        assert result.stop_reason == StopReason.NATURAL
        assert result.steps == 2
        assert result.final_response == "The answer is 5."

    @pytest.mark.asyncio
    async def test_max_steps(self):
        """Loop stops when max_steps is reached."""
        tc = ToolCall(id="call_1", name="noop", arguments={})
        registry = ToolRegistry()

        @registry.register(name="noop", description="No-op")
        async def noop() -> str:
            return "ok"

        llm = LLMClient()
        llm.complete = AsyncMock(return_value=_make_tool_response([tc]))

        config = LoopConfig(max_steps=3)
        loop = AgentLoop(llm=llm, tools=registry, config=config)
        result = await loop.run("loop forever")

        assert result.stop_reason == StopReason.MAX_STEPS
        assert result.steps == 3

    @pytest.mark.asyncio
    async def test_llm_error(self):
        """Loop stops on LLM error."""
        llm = LLMClient()
        llm.complete = AsyncMock(side_effect=Exception("API timeout"))

        loop = AgentLoop(llm=llm)
        result = await loop.run("hello")

        assert result.stop_reason == StopReason.ERROR
        assert "API timeout" in result.error

    @pytest.mark.asyncio
    async def test_unknown_tool(self):
        """Loop handles calls to unknown tools gracefully."""
        tc = ToolCall(id="call_1", name="nonexistent", arguments={})

        llm = LLMClient()
        llm.complete = AsyncMock(
            side_effect=[
                _make_tool_response([tc]),
                _make_text_response("Sorry, that tool doesn't exist."),
            ]
        )

        loop = AgentLoop(llm=llm)
        result = await loop.run("use the nonexistent tool")

        assert result.stop_reason == StopReason.NATURAL
        assert result.steps == 2

    @pytest.mark.asyncio
    async def test_abort(self):
        """Loop stops when abort() is called."""
        llm = LLMClient()
        llm.complete = AsyncMock(return_value=_make_text_response("Hello"))

        loop = AgentLoop(llm=llm)
        loop.abort()
        result = await loop.run("hello")

        assert result.stop_reason == StopReason.ABORTED
        assert result.steps == 0

    @pytest.mark.asyncio
    async def test_callbacks(self):
        """Verify callbacks are invoked."""
        on_assistant = MagicMock()
        on_tool = MagicMock()
        on_step = MagicMock()

        llm = LLMClient()
        llm.complete = AsyncMock(return_value=_make_text_response("done"))

        config = LoopConfig(
            on_assistant_message=on_assistant,
            on_tool_result=on_tool,
            on_step=on_step,
        )
        loop = AgentLoop(llm=llm, config=config)
        await loop.run("go")

        on_assistant.assert_called_once()
        on_step.assert_called_once()
        on_tool.assert_not_called()

    @pytest.mark.asyncio
    async def test_system_prompt_injected(self):
        """System prompt is added as the first message."""
        llm = LLMClient()
        llm.complete = AsyncMock(return_value=_make_text_response("ok"))

        config = LoopConfig(system_prompt="You are a test agent.")
        loop = AgentLoop(llm=llm, config=config)
        result = await loop.run("hi")

        messages = result.conversation.messages
        assert messages[0].role.value == "system"
        assert messages[0].content == "You are a test agent."


class TestAgent:
    @pytest.mark.asyncio
    async def test_basic_usage(self):
        """Agent wraps the loop for simple usage."""
        agent = Agent(model="gpt-4o-mini")
        agent._loop.llm.complete = AsyncMock(return_value=_make_text_response("Hi there!"))

        result = await agent.run("Hello")
        assert result.final_response == "Hi there!"

    @pytest.mark.asyncio
    async def test_register_tool(self):
        agent = Agent()

        @agent.register_tool(name="ping", description="Ping")
        async def ping() -> str:
            return "pong"

        assert "ping" in agent.tools

    def test_reset(self):
        agent = Agent()
        agent._conversation.append(Message.user("test"))
        assert len(agent._conversation) == 1
        agent.reset()
        assert len(agent._conversation) == 0
