# AgentKit

A modular, pluggable Agent Harness framework built from first principles.

AgentKit provides the building blocks for constructing AI agents with tool use, RAG, persistent memory, dynamic skills, sub-agent orchestration, and production-grade harness controls -- each module independently usable.

## Architecture

```
agentkit/
  core/       Agentic loop, LLM abstraction, tool registry, context management
  tools/      Built-in tools: file ops, shell, web
  rag/        Document loading, chunking, embedding, retrieval, reranking
  memory/     Working / episodic / semantic three-layer memory
  skills/     Skill registry, lazy loading, Agent Skills standard compatible
  agents/     Sub-agent orchestration, task dispatch, result aggregation
  harness/    Permissions, lifecycle hooks, sandbox, OpenTelemetry tracing
  app/        Interactive CLI (Rich TUI)
```

## Design Principles

- **Modular**: each package is independently installable -- use only what you need
- **Transparent**: every mechanism is implemented in readable Python, no hidden magic
- **Standards-first**: MCP for tool connectivity, Agent Skills for skill format
- **LLM-agnostic**: swap any model backend via litellm
- **Three-layer memory**: working (session) / episodic (experience) / semantic (knowledge graph), inspired by cognitive science

## Quick Start

```bash
# Install core
pip install agentkit

# Install with RAG support
pip install agentkit[rag]

# Install everything
pip install agentkit[all]
```

```python
import asyncio
from agentkit.core import Agent

async def main():
    agent = Agent(
        model="gpt-4o-mini",
        system_prompt="You are a helpful assistant. Use tools when needed.",
    )

    @agent.register_tool(name="calculator", description="Evaluate math expressions")
    async def calculator(expression: str) -> str:
        return str(eval(expression, {"__builtins__": {}}))

    result = await agent.run("What is 42 * 17?")
    print(result.final_response)  # "42 * 17 = 714"

asyncio.run(main())
```

## Development

```bash
# Clone and install for development
git clone https://github.com/yufeng/agentkit.git
cd agentkit
uv sync --all-extras

# Run tests
uv run pytest

# Lint
uv run ruff check .

# Type check
uv run mypy src/agentkit
```

## Documentation

- [Core Concepts Tutorial](docs/tutorial/01-core-concepts.md) -- Agentic loop, messages, tools, LLM, and how they fit together
- [Architecture Design](docs/architecture.md) -- Module design decisions, data flow, and comparison with Claude Code

## Roadmap

- [x] Phase 1: Core Agent Runtime (agentic loop, LLM, tools, context)
- [ ] Phase 2: Built-in Tools (file, shell, web, MCP client)
- [ ] Phase 3: RAG Pipeline (load, chunk, embed, retrieve, rerank)
- [ ] Phase 4: Memory System (working / episodic / semantic)
- [ ] Phase 5: Skill System (registry, lazy loading, Agent Skills standard)
- [ ] Phase 6: Sub-agent Orchestration (dispatch, aggregate, isolate)
- [ ] Phase 7: Harness Layer (permissions, hooks, sandbox, tracing)
- [ ] Phase 8: CLI Application (Rich TUI, config, plan mode)

## License

MIT
