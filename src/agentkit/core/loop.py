"""Agentic loop: the core execution engine.

The loop drives the agent through a gather -> act -> verify cycle:
1. GATHER: Collect context (conversation history, tool definitions, system prompt)
2. ACT: Send to LLM, parse response, execute any tool calls
3. VERIFY: Check results, decide whether to continue or stop

The loop continues autonomously until:
- The LLM responds with text only (no tool calls) -> natural stop
- Maximum steps reached -> forced stop
- An error occurs and cannot be recovered -> error stop
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from agentkit.core.llm import LLMClient, LLMConfig
from agentkit.core.message import Conversation, Message
from agentkit.core.tool import ToolRegistry

logger = logging.getLogger(__name__)


class StopReason(StrEnum):
    NATURAL = "natural"
    MAX_STEPS = "max_steps"
    ERROR = "error"
    ABORTED = "aborted"


@dataclass
class LoopConfig:
    """Configuration for the agentic loop."""

    max_steps: int = 20
    system_prompt: str = "You are a helpful AI assistant with access to tools."
    on_assistant_message: Callable[[Message], Any] | None = None
    on_tool_result: Callable[[Message], Any] | None = None
    on_step: Callable[[int, Message], Any] | None = None


@dataclass
class LoopResult:
    """The result of running the agentic loop."""

    conversation: Conversation
    stop_reason: StopReason
    steps: int
    final_response: str | None = None
    error: str | None = None


class AgentLoop:
    """The core agentic loop engine."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        config: LoopConfig | None = None,
    ) -> None:
        self.llm = llm or LLMClient()
        self.tools = tools or ToolRegistry()
        self.config = config or LoopConfig()
        self._aborted = False

    def abort(self) -> None:
        """Signal the loop to stop after the current step."""
        self._aborted = True

    async def run(self, user_input: str, conversation: Conversation | None = None) -> LoopResult:
        """Run the agentic loop with a user message.

        The loop sends the conversation to the LLM, executes any tool calls,
        appends results, and repeats until the LLM gives a final text response
        or max_steps is reached.
        """
        conv = conversation or Conversation()

        if not conv.messages or conv.messages[0].role.value != "system":
            conv.messages.insert(0, Message.system(self.config.system_prompt))

        conv.append(Message.user(user_input))

        steps = 0
        tool_defs = self.tools.to_openai_format() if len(self.tools) > 0 else None

        while steps < self.config.max_steps:
            if self._aborted:
                return LoopResult(
                    conversation=conv,
                    stop_reason=StopReason.ABORTED,
                    steps=steps,
                )

            steps += 1

            try:
                response = await self.llm.complete(conv, tools=tool_defs)
            except Exception as e:
                logger.error("LLM call failed at step %d: %s", steps, e)
                return LoopResult(
                    conversation=conv,
                    stop_reason=StopReason.ERROR,
                    steps=steps,
                    error=str(e),
                )

            assistant_msg = response.message
            conv.append(assistant_msg)
            await self._notify(self.config.on_assistant_message, assistant_msg)
            await self._notify(self.config.on_step, steps, assistant_msg)

            if not assistant_msg.has_tool_calls:
                return LoopResult(
                    conversation=conv,
                    stop_reason=StopReason.NATURAL,
                    steps=steps,
                    final_response=assistant_msg.content,
                )

            for tc in assistant_msg.tool_calls:
                result = await self.tools.execute(tc)
                tool_msg = Message.tool(
                    tool_call_id=result.tool_call_id,
                    content=result.content,
                    is_error=result.is_error,
                )
                conv.append(tool_msg)
                await self._notify(self.config.on_tool_result, tool_msg)

        return LoopResult(
            conversation=conv,
            stop_reason=StopReason.MAX_STEPS,
            steps=steps,
        )

    async def _notify(self, callback: Callable[..., Any] | None, *args: Any) -> None:
        if callback is None:
            return
        import asyncio

        result = callback(*args)
        if asyncio.iscoroutine(result):
            await result


class Agent:
    """High-level agent interface wrapping the agentic loop.

    Usage:
        agent = Agent(model="gpt-4o")
        result = await agent.run("What files are in the current directory?")
        print(result.final_response)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str = "You are a helpful AI assistant with access to tools.",
        max_steps: int = 20,
        tools: ToolRegistry | None = None,
        llm_config: LLMConfig | None = None,
    ) -> None:
        config = llm_config or LLMConfig(model=model)
        self.llm = LLMClient(config)
        self.tools = tools or ToolRegistry()
        self.loop_config = LoopConfig(
            max_steps=max_steps,
            system_prompt=system_prompt,
        )
        self._loop = AgentLoop(
            llm=self.llm,
            tools=self.tools,
            config=self.loop_config,
        )
        self._conversation = Conversation()

    async def run(self, user_input: str) -> LoopResult:
        """Send a message and run the agentic loop."""
        return await self._loop.run(user_input, self._conversation)

    def register_tool(
        self,
        name: str | None = None,
        description: str = "",
        parameters: dict[str, Any] | None = None,
    ) -> Callable:
        """Decorator to register a tool on this agent."""
        return self.tools.register(name=name, description=description, parameters=parameters)

    def reset(self) -> None:
        """Clear conversation history."""
        self._conversation = Conversation()
