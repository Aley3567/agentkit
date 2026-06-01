"""Message protocol for agent communication.

Defines the message types flowing through the agentic loop:
- User messages (human input)
- Assistant messages (LLM responses, may contain tool calls)
- Tool messages (tool execution results)
- System messages (instructions, context)
"""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"


class ToolCall(BaseModel):
    """A tool invocation requested by the assistant."""

    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The result of executing a tool call."""

    tool_call_id: str
    content: str
    is_error: bool = False


class Message(BaseModel):
    """A single message in the conversation."""

    id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:12]}")
    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_result: ToolResult | None = None
    timestamp: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def user(cls, content: str, **kwargs: Any) -> Message:
        return cls(role=Role.USER, content=content, **kwargs)

    @classmethod
    def assistant(
        cls,
        content: str | None = None,
        tool_calls: list[ToolCall] | None = None,
        **kwargs: Any,
    ) -> Message:
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls, **kwargs)

    @classmethod
    def tool(
        cls, tool_call_id: str, content: str, is_error: bool = False, **kwargs: Any
    ) -> Message:
        return cls(
            role=Role.TOOL,
            tool_result=ToolResult(tool_call_id=tool_call_id, content=content, is_error=is_error),
            **kwargs,
        )

    @classmethod
    def system(cls, content: str, **kwargs: Any) -> Message:
        return cls(role=Role.SYSTEM, content=content, **kwargs)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def to_llm_format(self) -> dict[str, Any]:
        """Convert to the dict format expected by LLM APIs (OpenAI-compatible)."""
        msg: dict[str, Any] = {"role": self.role.value}

        if self.role == Role.TOOL:
            if self.tool_result:
                msg["tool_call_id"] = self.tool_result.tool_call_id
                msg["content"] = self.tool_result.content
            return msg

        if self.content is not None:
            msg["content"] = self.content

        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": _serialize_arguments(tc.arguments),
                    },
                }
                for tc in self.tool_calls
            ]

        return msg


class Conversation(BaseModel):
    """An ordered sequence of messages forming a conversation."""

    messages: list[Message] = Field(default_factory=list)

    def append(self, message: Message) -> None:
        self.messages.append(message)

    def extend(self, messages: list[Message]) -> None:
        self.messages.extend(messages)

    @property
    def last(self) -> Message | None:
        return self.messages[-1] if self.messages else None

    @property
    def last_assistant(self) -> Message | None:
        for msg in reversed(self.messages):
            if msg.role == Role.ASSISTANT:
                return msg
        return None

    def get_pending_tool_calls(self) -> list[ToolCall]:
        """Get tool calls from the last assistant message that haven't been responded to."""
        last = self.last_assistant
        if not last or not last.tool_calls:
            return []

        responded_ids = {
            msg.tool_result.tool_call_id
            for msg in self.messages
            if msg.role == Role.TOOL and msg.tool_result
        }

        return [tc for tc in last.tool_calls if tc.id not in responded_ids]

    def to_llm_format(self) -> list[dict[str, Any]]:
        """Convert entire conversation to LLM API format."""
        return [msg.to_llm_format() for msg in self.messages]

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self):
        return iter(self.messages)


def _serialize_arguments(args: dict[str, Any]) -> str:
    import json

    return json.dumps(args, ensure_ascii=False)
