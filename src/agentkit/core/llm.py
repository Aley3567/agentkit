"""LLM abstraction layer.

Provides a unified interface for calling language models via litellm,
with support for streaming, tool calling, token counting, and model switching.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import tiktoken

from agentkit.core.message import Conversation, Message, Role, ToolCall


@dataclass
class LLMConfig:
    """Configuration for an LLM backend."""

    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 4096
    api_key: str | None = None
    api_base: str | None = None
    timeout: float = 120.0


@dataclass
class TokenUsage:
    """Token usage statistics for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResponse:
    """Response from an LLM call."""

    message: Message
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def content(self) -> str | None:
        return self.message.content

    @property
    def tool_calls(self) -> list[ToolCall] | None:
        return self.message.tool_calls


@dataclass
class StreamChunk:
    """A single chunk from a streaming LLM response."""

    delta_content: str | None = None
    delta_tool_call: dict[str, Any] | None = None
    finish_reason: str | None = None


class LLMClient:
    """Unified LLM client wrapping litellm."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._total_usage = TokenUsage()

    @property
    def total_usage(self) -> TokenUsage:
        return self._total_usage

    async def complete(
        self,
        conversation: Conversation,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a conversation to the LLM and get a complete response."""
        import litellm

        params = self._build_params(conversation, tools, **kwargs)
        response = await litellm.acompletion(**params)

        message = self._parse_response(response)
        usage = self._extract_usage(response)
        self._total_usage.prompt_tokens += usage.prompt_tokens
        self._total_usage.completion_tokens += usage.completion_tokens

        return LLMResponse(message=message, usage=usage, raw=response.model_dump())

    async def stream(
        self,
        conversation: Conversation,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a response from the LLM, yielding chunks as they arrive."""
        import litellm

        params = self._build_params(conversation, tools, stream=True, **kwargs)
        response = await litellm.acompletion(**params)

        async for chunk in response:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta is None:
                continue

            yield StreamChunk(
                delta_content=getattr(delta, "content", None),
                delta_tool_call=(
                    delta.tool_calls[0].model_dump()
                    if getattr(delta, "tool_calls", None)
                    else None
                ),
                finish_reason=chunk.choices[0].finish_reason,
            )

    async def stream_to_message(
        self,
        conversation: Conversation,
        tools: list[dict[str, Any]] | None = None,
        on_chunk: Any | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Stream a response and accumulate into a complete Message."""
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}

        async for chunk in self.stream(conversation, tools, **kwargs):
            if chunk.delta_content:
                content_parts.append(chunk.delta_content)
                if on_chunk:
                    await on_chunk(chunk.delta_content) if _is_coroutine(on_chunk) else on_chunk(
                        chunk.delta_content
                    )

            if chunk.delta_tool_call:
                tc = chunk.delta_tool_call
                idx = tc.get("index", 0)
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {"id": "", "name": "", "arguments": ""}
                acc = tool_calls_acc[idx]
                if tc.get("id"):
                    acc["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    acc["name"] = fn["name"]
                if fn.get("arguments"):
                    acc["arguments"] += fn["arguments"]

        content = "".join(content_parts) if content_parts else None
        parsed_tool_calls = None
        if tool_calls_acc:
            parsed_tool_calls = [
                ToolCall(
                    id=tc["id"],
                    name=tc["name"],
                    arguments=json.loads(tc["arguments"]) if tc["arguments"] else {},
                )
                for tc in tool_calls_acc.values()
            ]

        message = Message.assistant(content=content, tool_calls=parsed_tool_calls)
        return LLMResponse(message=message)

    def _build_params(
        self,
        conversation: Conversation,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": conversation.to_llm_format(),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.timeout,
        }

        if self.config.api_key:
            params["api_key"] = self.config.api_key
        if self.config.api_base:
            params["api_base"] = self.config.api_base

        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        params.update(kwargs)
        return params

    def _parse_response(self, response: Any) -> Message:
        choice = response.choices[0]
        msg = choice.message

        tool_calls = None
        if getattr(msg, "tool_calls", None):
            tool_calls = [
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments) if tc.function.arguments else {},
                )
                for tc in msg.tool_calls
            ]

        return Message(
            role=Role.ASSISTANT,
            content=getattr(msg, "content", None),
            tool_calls=tool_calls,
        )

    def _extract_usage(self, response: Any) -> TokenUsage:
        usage = getattr(response, "usage", None)
        if usage is None:
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens in a text string using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def count_message_tokens(messages: list[dict[str, Any]], model: str = "gpt-4o") -> int:
    """Estimate token count for a list of messages in OpenAI format."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = 0
    for msg in messages:
        tokens += 4  # per-message overhead
        for _key, value in msg.items():
            if isinstance(value, str):
                tokens += len(encoding.encode(value))
            elif isinstance(value, list):
                tokens += len(encoding.encode(json.dumps(value, ensure_ascii=False)))
    tokens += 2  # conversation overhead
    return tokens


def _is_coroutine(fn: Any) -> bool:
    import asyncio

    return asyncio.iscoroutinefunction(fn)
