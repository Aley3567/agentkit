# AgentKit 核心概念教程

本教程从零开始，带你理解 AI Agent 的核心机制，并用 AgentKit 构建一个能自主使用工具的 Agent。

## 目录

1. [什么是 Agentic Loop](#1-什么是-agentic-loop)
2. [消息协议：Agent 的语言](#2-消息协议agent-的语言)
3. [工具系统：Agent 的手脚](#3-工具系统agent-的手脚)
4. [LLM 抽象层：Agent 的大脑](#4-llm-抽象层agent-的大脑)
5. [组装完整 Agent](#5-组装完整-agent)
6. [深入理解：Agent 是怎么"思考"的](#6-深入理解agent-是怎么思考的)

---

## 1. 什么是 Agentic Loop

传统的 LLM 调用是**一问一答**：你发一条消息，模型回复一条消息，结束。

Agent 的核心区别是**自主循环**：模型可以决定"我需要先查一些东西"，调用工具获取信息，再决定下一步，直到任务完成。

```
用户: "这个项目有多少个 Python 文件？"

  ┌─────────────────────────────────────┐
  │          Agentic Loop               │
  │                                     │
  │  Step 1: LLM 决定调用 shell 工具    │
  │    → 执行 find . -name "*.py"       │
  │    → 获得文件列表                    │
  │                                     │
  │  Step 2: LLM 决定调用 wc 工具       │
  │    → 执行 wc -l 统计                │
  │    → 获得行数                        │
  │                                     │
  │  Step 3: LLM 生成最终回答           │
  │    → "共 42 个 Python 文件..."       │
  │    → 没有工具调用 → 循环结束         │
  └─────────────────────────────────────┘

用户看到: "共 42 个 Python 文件，总计 3,217 行代码。"
```

这就是 **gather → act → verify** 循环：

- **Gather**: 收集上下文（对话历史、工具定义、系统指令）
- **Act**: 发送给 LLM，执行它请求的工具调用
- **Verify**: 检查结果，决定是继续循环还是给出最终回答

循环在以下情况停止：
- LLM 回复了纯文本（没有工具调用）→ 自然停止
- 达到最大步数限制 → 强制停止
- 发生不可恢复的错误 → 错误停止

---

## 2. 消息协议：Agent 的语言

Agent 系统中的所有通信都通过**消息**进行。理解消息协议是理解 Agent 的第一步。

### 四种角色

```python
from agentkit.core import Message, Role

# 1. System: 给 Agent 的指令，定义它的行为边界
system_msg = Message.system("你是一个文件管理助手，只能操作当前目录下的文件。")

# 2. User: 人类的输入
user_msg = Message.user("帮我统计一下 src 目录下有多少个 .py 文件")

# 3. Assistant: LLM 的回复（可能包含工具调用）
assistant_msg = Message.assistant("让我来查一下。")

# 4. Tool: 工具执行的结果
tool_msg = Message.tool(tool_call_id="call_abc123", content="找到 15 个 .py 文件")
```

### 工具调用消息

当 LLM 决定使用工具时，它的回复会包含 `tool_calls`：

```python
from agentkit.core import Message, ToolCall

# LLM 的回复可以同时包含文本和工具调用
tc = ToolCall(
    id="call_abc123",
    name="shell",
    arguments={"command": "find src -name '*.py' | wc -l"}
)
msg = Message.assistant(
    content="让我查一下文件数量。",
    tool_calls=[tc]
)

# 检查是否有工具调用
print(msg.has_tool_calls)  # True
print(msg.tool_calls[0].name)  # "shell"
```

### 对话管理

`Conversation` 管理消息的有序序列：

```python
from agentkit.core import Conversation, Message, ToolCall

conv = Conversation()
conv.append(Message.system("你是一个助手。"))
conv.append(Message.user("你好"))
conv.append(Message.assistant("你好！有什么可以帮你的？"))

# 查看最后一条消息
print(conv.last.content)  # "你好！有什么可以帮你的？"

# 查看最后一条 assistant 消息
print(conv.last_assistant.content)  # "你好！有什么可以帮你的？"

# 追踪未完成的工具调用
tc = ToolCall(id="call_1", name="search", arguments={"query": "test"})
conv.append(Message.assistant(tool_calls=[tc]))
print(conv.get_pending_tool_calls())  # [ToolCall(id="call_1", ...)]

# 添加工具结果后，pending 变空
conv.append(Message.tool(tool_call_id="call_1", content="找到 3 个结果"))
print(conv.get_pending_tool_calls())  # []
```

### 转换为 LLM API 格式

所有消息都可以转为 OpenAI 兼容格式（litellm 统一了各家 API）：

```python
conv = Conversation()
conv.append(Message.system("You are helpful."))
conv.append(Message.user("Hello"))

# 转换为 API 格式
api_messages = conv.to_llm_format()
# [
#   {"role": "system", "content": "You are helpful."},
#   {"role": "user", "content": "Hello"}
# ]
```

### 设计要点

为什么消息协议这么重要？因为它是 Agent 系统中所有组件的通信契约：

1. **LLM 返回的工具调用** → 解析为 `ToolCall` 对象
2. **工具执行的结果** → 封装为 `ToolResult` → 包装为 `Message.tool()`
3. **整个对话历史** → 通过 `Conversation.to_llm_format()` 发回给 LLM

这就是为什么 Claude Code、OpenAI Agents SDK 等框架都有自己的消息协议层——它是 Agent 架构的基石。

---

## 3. 工具系统：Agent 的手脚

工具让 Agent 能与外部世界交互。每个工具有三个要素：
- **定义**（JSON Schema）：告诉 LLM 这个工具能做什么、需要什么参数
- **实现**（函数）：实际执行逻辑
- **结果**（ToolResult）：返回给 LLM 的执行结果

### 注册工具

最简单的方式是用装饰器：

```python
from agentkit.core import ToolRegistry

registry = ToolRegistry()

@registry.register(name="calculator", description="计算数学表达式的值")
async def calculator(expression: str) -> str:
    """expression: 一个合法的 Python 数学表达式，如 '2 + 3 * 4'"""
    try:
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"

@registry.register(name="get_weather", description="查询城市天气")
async def get_weather(city: str, unit: str = "celsius") -> str:
    """
    city: 城市名称
    unit: 温度单位，celsius 或 fahrenheit
    """
    # 实际项目中这里会调用天气 API
    return f"{city} 当前 25°C，晴"
```

### 参数自动推断

AgentKit 会从函数签名自动生成 JSON Schema：

```python
# 上面的 get_weather 函数会自动生成：
# {
#   "type": "object",
#   "properties": {
#     "city": {"type": "string"},
#     "unit": {"type": "string"}
#   },
#   "required": ["city"]   ← unit 有默认值，所以不是 required
# }
```

你也可以手动指定完整的 JSON Schema：

```python
@registry.register(
    name="search",
    description="搜索文件内容",
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "正则表达式模式"
            },
            "path": {
                "type": "string",
                "description": "搜索路径",
                "default": "."
            },
            "max_results": {
                "type": "integer",
                "description": "最大结果数",
                "default": 10
            }
        },
        "required": ["pattern"]
    }
)
async def search(pattern: str, path: str = ".", max_results: int = 10) -> str:
    # ...
    pass
```

### 工具执行

工具注册后，可以通过 `ToolCall` 来调用：

```python
from agentkit.core import ToolCall

# 模拟 LLM 返回的工具调用
tc = ToolCall(id="call_001", name="calculator", arguments={"expression": "42 * 17"})

# 执行
result = await registry.execute(tc)
print(result.content)     # "714"
print(result.is_error)    # False
print(result.tool_call_id)  # "call_001"

# 调用不存在的工具
tc_bad = ToolCall(id="call_002", name="nonexistent", arguments={})
result = await registry.execute(tc_bad)
print(result.is_error)    # True
print(result.content)     # "Error: unknown tool 'nonexistent'. Available: calculator, get_weather"
```

### 转为 LLM API 格式

注册的工具会转成 OpenAI function-calling 格式发给 LLM：

```python
tools_for_llm = registry.to_openai_format()
# [
#   {
#     "type": "function",
#     "function": {
#       "name": "calculator",
#       "description": "计算数学表达式的值",
#       "parameters": {
#         "type": "object",
#         "properties": {"expression": {"type": "string"}},
#         "required": ["expression"]
#       }
#     }
#   },
#   ...
# ]
```

### 设计要点

工具系统的核心设计决策：

1. **同步/异步统一**：`execute_fn` 可以是同步或异步函数，框架自动处理
2. **错误不崩溃**：工具执行出错会返回 `is_error=True` 的 ToolResult，让 LLM 决定怎么处理
3. **Schema 自动推断**：降低使用门槛，但保留手动指定的能力
4. **与 LLM API 对齐**：直接生成 OpenAI 格式，无需额外转换

---

## 4. LLM 抽象层：Agent 的大脑

LLM 抽象层负责与语言模型通信，通过 litellm 统一所有模型提供商的接口。

### 基本配置

```python
from agentkit.core import LLMClient, LLMConfig

# 默认配置
client = LLMClient()  # 使用 gpt-4o-mini

# 自定义配置
config = LLMConfig(
    model="claude-sonnet-4-20250514",   # 或 "gpt-4o", "deepseek-chat" 等
    temperature=0.0,        # 0 = 确定性输出，适合工具调用
    max_tokens=4096,
    api_key="sk-...",       # 也可以通过环境变量设置
)
client = LLMClient(config)
```

### 支持的模型

通过 litellm，AgentKit 支持 100+ 模型：

```python
# OpenAI
LLMConfig(model="gpt-4o")
LLMConfig(model="gpt-4o-mini")

# Anthropic
LLMConfig(model="claude-sonnet-4-20250514")
LLMConfig(model="claude-haiku-4-5-20251001")

# 本地模型 (Ollama)
LLMConfig(model="ollama/llama3.1", api_base="http://localhost:11434")

# DeepSeek
LLMConfig(model="deepseek/deepseek-chat")
```

### 完整调用

```python
from agentkit.core import Conversation, Message, LLMClient

client = LLMClient()
conv = Conversation()
conv.append(Message.system("你是一个有用的助手。"))
conv.append(Message.user("什么是 agentic loop？"))

# 不带工具的简单调用
response = await client.complete(conv)
print(response.content)
print(response.usage.total_tokens)

# 带工具的调用
tools = registry.to_openai_format()
response = await client.complete(conv, tools=tools)
if response.message.has_tool_calls:
    for tc in response.message.tool_calls:
        print(f"LLM 想调用: {tc.name}({tc.arguments})")
```

### 流式输出

```python
# 方式 1：手动处理每个 chunk
async for chunk in client.stream(conv):
    if chunk.delta_content:
        print(chunk.delta_content, end="", flush=True)

# 方式 2：流式输出同时累积为完整消息
response = await client.stream_to_message(
    conv,
    tools=tools,
    on_chunk=lambda text: print(text, end="", flush=True)
)
# response.message 是累积后的完整消息
```

### Token 计数

```python
from agentkit.core import count_tokens

tokens = count_tokens("Hello, world!")
print(f"Token 数: {tokens}")  # 4

# 估算对话的 token 数
from agentkit.core.llm import count_message_tokens
msg_tokens = count_message_tokens(conv.to_llm_format())
print(f"对话 token 数: {msg_tokens}")
```

### 设计要点

1. **模型无关**：通过 litellm 抽象，切换模型只需改一行配置
2. **流式优先**：生产环境中流式输出是必须的（用户等不了 30 秒的空白）
3. **用量追踪**：`client.total_usage` 累计所有调用的 token 消耗
4. **懒加载**：`import litellm` 放在方法内部，不影响不需要 LLM 的模块导入速度

---

## 5. 组装完整 Agent

现在把所有部件组装起来，构建一个能自主使用工具的 Agent。

### 方式 1：用 Agent 高级接口（推荐）

```python
import asyncio
from agentkit.core import Agent

async def main():
    # 创建 Agent
    agent = Agent(
        model="gpt-4o-mini",
        system_prompt="你是一个数学助手。用 calculator 工具来计算。",
        max_steps=10,
    )

    # 注册工具
    @agent.register_tool(name="calculator", description="计算数学表达式")
    async def calculator(expression: str) -> str:
        try:
            return str(eval(expression, {"__builtins__": {}}))
        except Exception as e:
            return f"错误: {e}"

    # 运行
    result = await agent.run("计算 (15 + 27) * 3 - 18 / 2 的结果")

    print(f"回答: {result.final_response}")
    print(f"步数: {result.steps}")
    print(f"停止原因: {result.stop_reason.value}")

asyncio.run(main())
```

### 方式 2：用 AgentLoop 底层接口（更灵活）

```python
import asyncio
from agentkit.core import AgentLoop, LLMClient, LLMConfig, LoopConfig, ToolRegistry

async def main():
    # 1. 配置 LLM
    llm = LLMClient(LLMConfig(model="gpt-4o-mini"))

    # 2. 注册工具
    tools = ToolRegistry()

    @tools.register(name="read_file", description="读取文件内容")
    async def read_file(path: str) -> str:
        try:
            with open(path) as f:
                return f.read()
        except FileNotFoundError:
            return f"文件不存在: {path}"

    @tools.register(name="list_files", description="列出目录下的文件")
    async def list_files(directory: str = ".") -> str:
        import os
        files = os.listdir(directory)
        return "\n".join(files)

    # 3. 配置循环
    config = LoopConfig(
        max_steps=15,
        system_prompt="你是一个文件管理助手。使用工具来帮用户查看文件。",
        on_step=lambda step, msg: print(f"[Step {step}] {msg.role.value}: {msg.content or '(tool call)'}"),
    )

    # 4. 创建并运行循环
    loop = AgentLoop(llm=llm, tools=tools, config=config)
    result = await loop.run("列出当前目录的文件，然后读取 README.md 的前几行")

    print(f"\n最终回答: {result.final_response}")

asyncio.run(main())
```

### 运行效果

```
[Step 1] assistant: (tool call)          ← LLM 决定先调用 list_files
[Step 2] assistant: (tool call)          ← LLM 决定再调用 read_file
[Step 3] assistant: 当前目录下有...      ← LLM 给出最终回答，循环结束

最终回答: 当前目录下有以下文件：
- README.md
- pyproject.toml
- src/
- tests/

README.md 的内容如下：
# AgentKit
A modular, pluggable Agent Harness framework...
```

---

## 6. 深入理解：Agent 是怎么"思考"的

让我们跟踪一次完整的 Agent 执行过程，看看每一步发生了什么。

### 完整执行流程

```
用户输入: "42 * 17 等于多少？"

═══════ Step 1 ═══════

发送给 LLM 的消息:
  [system] "你是一个数学助手。用 calculator 工具来计算。"
  [user]   "42 * 17 等于多少？"

  + 工具定义:
    calculator(expression: str) -> "计算数学表达式"

LLM 返回:
  {
    "role": "assistant",
    "content": null,                        ← 没有文本
    "tool_calls": [{                        ← 有工具调用
      "id": "call_abc123",
      "function": {
        "name": "calculator",
        "arguments": "{\"expression\": \"42 * 17\"}"
      }
    }]
  }

框架执行:
  → 解析工具调用: calculator(expression="42 * 17")
  → 执行函数: eval("42 * 17") = 714
  → 生成 ToolResult(content="714")
  → 追加到对话历史

═══════ Step 2 ═══════

发送给 LLM 的消息:
  [system]    "你是一个数学助手..."
  [user]      "42 * 17 等于多少？"
  [assistant] tool_calls: [calculator("42 * 17")]    ← Step 1 的 LLM 回复
  [tool]      "714"                                   ← 工具执行结果

LLM 返回:
  {
    "role": "assistant",
    "content": "42 × 17 = 714",             ← 有文本
    "tool_calls": null                       ← 没有工具调用
  }

框架判断:
  → 没有工具调用 → 自然停止
  → 返回 LoopResult(final_response="42 × 17 = 714", steps=2)
```

### 关键设计决策

**Q: 为什么 LLM 能"决定"调用工具？**

因为工具定义作为 JSON Schema 发送给了 LLM。模型在训练时学会了：当问题需要外部信息或计算时，生成 `tool_calls` 而不是直接回答。这不是魔法，是模型的能力。

**Q: 为什么要有 max_steps 限制？**

防止 Agent 陷入无限循环。如果 LLM 每次都返回工具调用（比如不断搜索但找不到答案），max_steps 会强制停止。

**Q: 工具执行出错怎么办？**

错误会作为 `is_error=True` 的结果返回给 LLM，让它决定：重试、换个方法、还是告诉用户。这就是 Agent 的"自我纠正"能力。

**Q: 这和 Claude Code 的架构有什么关系？**

Claude Code 的核心也是这个 agentic loop，但更复杂：
- 有 **context management**（上下文接近满时自动压缩旧消息）
- 有 **permission system**（某些工具需要用户审批）
- 有 **sub-agent**（复杂任务委派给子 Agent）
- 有 **hooks**（工具执行前后的生命周期回调）

这些都是我们后续 Phase 要实现的模块。

---

## 下一步

- [02-context-management.md](02-context-management.md) → 上下文窗口管理与自动压缩
- [03-built-in-tools.md](03-built-in-tools.md) → 文件操作、Shell 执行、MCP 协议
- [04-rag-pipeline.md](04-rag-pipeline.md) → RAG 全链路：分块、嵌入、检索、重排序
