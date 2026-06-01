"""Example: A simple agent with a calculator tool.

Run with: uv run python examples/01_simple_agent.py

Requires OPENAI_API_KEY or ANTHROPIC_API_KEY in environment.
"""

import asyncio

from agentkit.core import Agent


async def main():
    agent = Agent(
        model="gpt-4o-mini",
        system_prompt="You are a helpful assistant. Use the calculator tool for math.",
        max_steps=5,
    )

    @agent.register_tool(name="calculator", description="Evaluate a math expression")
    async def calculator(expression: str) -> str:
        """expression: A Python math expression to evaluate"""
        try:
            result = eval(expression, {"__builtins__": {}})
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    result = await agent.run("What is 42 * 17 + 3?")

    print(f"Stop reason: {result.stop_reason.value}")
    print(f"Steps: {result.steps}")
    print(f"Response: {result.final_response}")


if __name__ == "__main__":
    asyncio.run(main())
