"""Tool registry and execution protocol.

Tools are the primary way agents interact with the external world.
Each tool has a name, description, JSON Schema for parameters, and an
async execute function. The registry manages discovery and dispatch.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, get_type_hints

from agentkit.core.message import ToolCall, ToolResult


@dataclass
class ToolDefinition:
    """The schema definition of a tool, sent to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


ExecuteFn = Callable[..., Coroutine[Any, Any, str] | str]


@dataclass
class Tool:
    """A registered tool with its definition and implementation."""

    definition: ToolDefinition
    execute_fn: ExecuteFn

    @property
    def name(self) -> str:
        return self.definition.name

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute the tool with the given arguments, returning a ToolResult."""
        try:
            result = self.execute_fn(**arguments)
            if inspect.isawaitable(result):
                result = await result
            return ToolResult(tool_call_id="", content=str(result))
        except Exception as e:
            return ToolResult(
                tool_call_id="",
                content=f"Error: {type(e).__name__}: {e}",
                is_error=True,
            )


class ToolRegistry:
    """Registry for tool discovery and dispatch."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str | None = None,
        description: str = "",
        parameters: dict[str, Any] | None = None,
    ) -> Callable[[ExecuteFn], ExecuteFn]:
        """Decorator to register a function as a tool.

        Usage:
            registry = ToolRegistry()

            @registry.register(name="calculator", description="Evaluate math")
            async def calculator(expression: str) -> str:
                return str(eval(expression))
        """

        def decorator(fn: ExecuteFn) -> ExecuteFn:
            tool_name = name or fn.__name__
            tool_desc = description or fn.__doc__ or ""
            tool_params = parameters or _infer_parameters(fn)

            tool = Tool(
                definition=ToolDefinition(
                    name=tool_name,
                    description=tool_desc,
                    parameters=tool_params,
                ),
                execute_fn=fn,
            )
            self._tools[tool_name] = tool
            return fn

        return decorator

    def add(self, tool: Tool) -> None:
        """Register a pre-built Tool object."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def remove(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    @property
    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    @property
    def names(self) -> list[str]:
        return list(self._tools.keys())

    def to_openai_format(self) -> list[dict[str, Any]]:
        """Get all tool definitions in OpenAI function-calling format."""
        return [t.definition.to_openai_format() for t in self._tools.values()]

    async def execute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool call and return the result."""
        tool = self._tools.get(tool_call.name)
        if tool is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                content=(
                    f"Error: unknown tool '{tool_call.name}'. "
                    f"Available: {', '.join(self.names)}"
                ),
                is_error=True,
            )

        result = await tool.execute(tool_call.arguments)
        result.tool_call_id = tool_call.id
        return result

    async def execute_many(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """Execute multiple tool calls sequentially."""
        return [await self.execute(tc) for tc in tool_calls]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools


def _infer_parameters(fn: Callable[..., Any]) -> dict[str, Any]:
    """Infer JSON Schema parameters from a function's type hints."""
    hints = get_type_hints(fn)
    sig = inspect.signature(fn)

    properties: dict[str, Any] = {}
    required: list[str] = []

    type_map: dict[type, str] = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
    }

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        hint = hints.get(param_name, str)
        json_type = type_map.get(hint, "string")

        prop: dict[str, str] = {"type": json_type}

        doc = fn.__doc__
        if doc:
            for line in doc.splitlines():
                stripped = line.strip()
                if stripped.startswith(f"{param_name}:"):
                    prop["description"] = stripped[len(param_name) + 1 :].strip()
                    break

        properties[param_name] = prop

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required

    return schema
