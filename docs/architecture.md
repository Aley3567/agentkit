# AgentKit 架构设计

## 总体架构

```
┌──────────────────────────────────────────────────────────┐
│                      CLI / App                            │
│  Interactive TUI, config loading, session management      │
├──────────────────────────────────────────────────────────┤
│                      Harness                              │
│  Permissions, hooks, sandbox, tracing                     │
├────────────────┬──────────────┬──────────────────────────┤
│   Sub-agents   │    Skills    │        Memory            │
│  Orchestrator  │   Registry   │  Working / Episodic /    │
│  Explorer      │   Loader     │  Semantic                │
│  Planner       │   Executor   │  Manager                 │
│  Coder         │              │                          │
├────────────────┴──────────────┴──────────────────────────┤
│                     RAG Pipeline                          │
│  Loader → Chunker → Embedder → Store → Retriever         │
├──────────────────────────────────────────────────────────┤
│                    Built-in Tools                         │
│  File ops, Shell, Web, MCP client                        │
├──────────────────────────────────────────────────────────┤
│                    Core Runtime                           │
│  AgentLoop, LLMClient, ToolRegistry, ContextManager      │
│  Message protocol, Conversation                          │
└──────────────────────────────────────────────────────────┘
```

自底向上依赖：上层模块依赖下层，同层模块之间无依赖。每层可独立使用。

---

## Core Runtime 层

### Message Protocol (`core/message.py`)

**职责**: 定义 Agent 系统中所有通信的数据格式。

**设计决策**:

| 决策 | 理由 |
|------|------|
| 用 Pydantic BaseModel | 自带验证、序列化、类型安全 |
| 工厂方法 `Message.user()` / `.assistant()` / `.tool()` | 比直接构造更清晰，不容易填错 role |
| `to_llm_format()` 返回 dict | 与 OpenAI API 格式对齐，litellm 直接用 |
| `Conversation.get_pending_tool_calls()` | 追踪哪些工具调用还没有回复，loop 需要这个信息 |
| ToolCall 和 ToolResult 分开 | 调用和结果是不同时刻产生的，生命周期不同 |

**与 Claude Code 的对应关系**:

Claude Code 内部也有一套消息协议，把 Anthropic API 的 content block 格式
（text / tool_use / tool_result）映射到内部表示。AgentKit 选择了 OpenAI
兼容格式作为内部表示，因为 litellm 的统一层基于这个格式。

### LLM Abstraction (`core/llm.py`)

**职责**: 屏蔽不同 LLM 提供商的差异，提供统一的调用接口。

**设计决策**:

| 决策 | 理由 |
|------|------|
| 基于 litellm 而非直接调用 | litellm 已经统一了 100+ 模型的接口，不重复造轮子 |
| 懒 import litellm | `import litellm` 较慢（~500ms），放在方法内避免影响启动速度 |
| 分离 `stream()` 和 `stream_to_message()` | 前者给细粒度控制，后者给常见场景便利 |
| `_total_usage` 累计 | 方便成本追踪，不需要外部聚合 |
| `LLMConfig` 独立于 `LLMClient` | 配置可序列化/传递，client 有状态（累计 usage） |

**Token 计数的权衡**:

精确计数需要知道具体模型的 tokenizer。tiktoken 支持 OpenAI 模型，其他模型
用 `cl100k_base` 近似。这在大多数场景够用——上下文管理需要的是"够不够"的判断，
不需要精确到个位数。

### Tool Registry (`core/tool.py`)

**职责**: 工具的注册、发现、Schema 生成和执行。

**设计决策**:

| 决策 | 理由 |
|------|------|
| 装饰器注册 | Python 生态惯例，代码即文档 |
| 参数从类型标注推断 | 降低使用门槛，但保留手动 Schema 的能力 |
| 同步/异步函数统一 | 用 `inspect.isawaitable()` 透明处理，调用者不需关心 |
| 执行错误不抛异常 | 返回 `is_error=True` 的 ToolResult，由 LLM 决定如何处理 |
| `execute_many` 是顺序执行 | 并行执行需要考虑资源竞争，留到 harness 层处理 |

**与 MCP 的关系**:

MCP (Model Context Protocol) 定义了外部工具的发现和调用协议。AgentKit 的
ToolRegistry 管理本地工具，Phase 2 会实现 MCP client 来连接外部 MCP server，
两者的工具在 registry 中统一管理。

### Agentic Loop (`core/loop.py`)

**职责**: 驱动 Agent 的自主执行循环。

**设计决策**:

| 决策 | 理由 |
|------|------|
| while 循环 + max_steps | 最简单有效的控制结构，避免递归栈溢出 |
| 工具顺序执行 | 简单可靠，并行执行留到 harness 层 |
| callback 而非事件系统 | Phase 1 不需要事件总线的复杂度 |
| `abort()` 方法 | 支持外部信号中断，如用户按 Ctrl+C |
| Agent 包装 AgentLoop | 高级接口给简单场景，底层接口给定制需求 |

**循环终止的四种原因**:

```
NATURAL   → LLM 回复纯文本，任务完成
MAX_STEPS → 达到步数上限，防止无限循环
ERROR     → LLM 调用失败，不可恢复
ABORTED   → 外部信号中断
```

**与 Claude Code 的对比**:

Claude Code 的 agentic loop 更复杂：
- 有 permission check（工具执行前检查权限）
- 有 hook 触发（PreToolUse / PostToolUse）
- 有 context compaction（上下文满时自动压缩）
- 有 checkpoint（每次编辑前快照文件状态）
- 有 streaming 渲染（实时显示 LLM 输出）

这些能力分别在 Phase 7 (harness)、Phase 1 后续 (context)、Phase 8 (cli) 中实现。

---

## 模块间的数据流

一次完整的 Agent 执行中，数据如何流动：

```
User Input
    │
    ▼
┌─────────────┐    ┌─────────────┐
│ AgentLoop   │───▶│ LLMClient   │──── API call ──▶ LLM Provider
│             │◀───│             │◀─── response ───
│   ┌─────┐   │    └─────────────┘
│   │while│   │
│   │ loop│   │    ┌─────────────┐
│   │     │   │───▶│ToolRegistry │
│   │     │   │    │  ┌───────┐  │
│   │     │   │    │  │ Tool  │──┼──── execute ──▶ External World
│   │     │   │    │  └───────┘  │◀─── result  ───
│   └─────┘   │    └─────────────┘
│             │
│  ┌────────┐ │
│  │Conver- │ │    对话历史在循环中不断增长：
│  │sation  │ │    [system, user, assistant, tool, assistant, tool, ...]
│  └────────┘ │
└─────────────┘
    │
    ▼
LoopResult
  .final_response  → 给用户看的最终回答
  .conversation    → 完整对话历史
  .steps           → 执行了几步
  .stop_reason     → 为什么停止
```

---

## 后续模块预览

### Context Manager (Phase 1 补充)

管理上下文窗口大小，在接近限制时自动压缩旧消息。

核心挑战：压缩时保留关键信息（工具结果、关键决策），丢弃冗余信息（重复的系统提示、早期的探索性对话）。

### RAG Pipeline (Phase 3)

```
Documents → Loader → Chunker → Embedder → VectorStore
                                              │
User Query → Embedder ─────────────────────▶ Retriever → Reranker → Context
```

### Three-Layer Memory (Phase 4)

```
Working Memory   ← 当前会话的上下文窗口（短期）
    │
Episodic Memory  ← 历史经验，带时间衰减（中期）
    │
Semantic Memory  ← 知识图谱 + RAG 索引（长期）
    │
Memory Manager   ← 自动提取、存储、检索、遗忘
```

灵感来源：认知科学中的多存储模型 (Atkinson-Shiffrin)。Working memory
对应感觉记忆 + 短期记忆，episodic 对应情景记忆，semantic 对应语义记忆。

### Skill System (Phase 5)

```
skills/
  code-review/
    SKILL.md          ← YAML frontmatter + 指令
    templates/        ← 模板文件
    prompts/          ← prompt 片段

SKILL.md 格式：
---
name: code-review
description: Review code changes for bugs and style
trigger: "when user says /review or asks for code review"
tools: [read_file, grep, shell]
---

## Instructions
1. Read the diff ...
```

### Sub-agent Orchestration (Phase 6)

```
Main Agent (Orchestrator)
    │
    ├──▶ Explorer Agent  ← 只读工具，用便宜模型，搜索代码
    │       独立上下文窗口
    │       返回摘要给主 Agent
    │
    ├──▶ Planner Agent   ← 只读工具，规划方案
    │
    └──▶ Coder Agent     ← 完整工具，执行修改
```

核心设计：每个 sub-agent 运行在独立上下文窗口中。完成后只把摘要返回给主 Agent，
保护主对话的上下文空间不被探索性内容占满。

### Harness Layer (Phase 7)

```
Tool Call
    │
    ▼
Permission Check ──▶ Denied? → 返回拒绝消息
    │
    ▼ Allowed
PreToolUse Hook  ──▶ 日志、审计、修改参数
    │
    ▼
Sandbox Execute  ──▶ 文件系统隔离、命令白名单
    │
    ▼
PostToolUse Hook ──▶ 日志、检查结果、触发告警
    │
    ▼
Trace Export     ──▶ OpenTelemetry span
```
