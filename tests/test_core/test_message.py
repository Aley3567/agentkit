"""Tests for the message protocol."""

from agentkit.core.message import Conversation, Message, Role, ToolCall


class TestMessage:
    def test_user_message(self):
        msg = Message.user("hello")
        assert msg.role == Role.USER
        assert msg.content == "hello"
        assert msg.id.startswith("msg_")

    def test_assistant_message(self):
        msg = Message.assistant("world")
        assert msg.role == Role.ASSISTANT
        assert msg.content == "world"

    def test_assistant_with_tool_calls(self):
        tc = ToolCall(name="calculator", arguments={"expression": "2+2"})
        msg = Message.assistant(content="Let me calculate.", tool_calls=[tc])
        assert msg.has_tool_calls
        assert msg.tool_calls[0].name == "calculator"

    def test_tool_message(self):
        msg = Message.tool(tool_call_id="call_abc", content="4")
        assert msg.role == Role.TOOL
        assert msg.tool_result.tool_call_id == "call_abc"
        assert msg.tool_result.content == "4"
        assert not msg.tool_result.is_error

    def test_tool_error_message(self):
        msg = Message.tool(tool_call_id="call_abc", content="division by zero", is_error=True)
        assert msg.tool_result.is_error

    def test_system_message(self):
        msg = Message.system("You are a helpful assistant.")
        assert msg.role == Role.SYSTEM
        assert msg.content == "You are a helpful assistant."

    def test_to_llm_format_user(self):
        msg = Message.user("hi")
        fmt = msg.to_llm_format()
        assert fmt == {"role": "user", "content": "hi"}

    def test_to_llm_format_assistant_with_tools(self):
        tc = ToolCall(id="call_123", name="search", arguments={"query": "test"})
        msg = Message.assistant(content="Searching...", tool_calls=[tc])
        fmt = msg.to_llm_format()
        assert fmt["role"] == "assistant"
        assert fmt["content"] == "Searching..."
        assert len(fmt["tool_calls"]) == 1
        assert fmt["tool_calls"][0]["id"] == "call_123"
        assert fmt["tool_calls"][0]["function"]["name"] == "search"

    def test_to_llm_format_tool(self):
        msg = Message.tool(tool_call_id="call_123", content="result")
        fmt = msg.to_llm_format()
        assert fmt == {"role": "tool", "tool_call_id": "call_123", "content": "result"}

    def test_timestamp_auto_set(self):
        msg = Message.user("hi")
        assert msg.timestamp > 0


class TestConversation:
    def test_empty(self):
        conv = Conversation()
        assert len(conv) == 0
        assert conv.last is None

    def test_append(self):
        conv = Conversation()
        conv.append(Message.user("hi"))
        assert len(conv) == 1
        assert conv.last.content == "hi"

    def test_last_assistant(self):
        conv = Conversation()
        conv.append(Message.system("sys"))
        conv.append(Message.user("hi"))
        conv.append(Message.assistant("hello"))
        conv.append(Message.user("bye"))
        assert conv.last_assistant.content == "hello"

    def test_pending_tool_calls(self):
        conv = Conversation()
        tc1 = ToolCall(id="call_1", name="search", arguments={})
        tc2 = ToolCall(id="call_2", name="read", arguments={})
        conv.append(Message.assistant(tool_calls=[tc1, tc2]))
        conv.append(Message.tool(tool_call_id="call_1", content="found"))

        pending = conv.get_pending_tool_calls()
        assert len(pending) == 1
        assert pending[0].id == "call_2"

    def test_to_llm_format(self):
        conv = Conversation()
        conv.append(Message.system("sys"))
        conv.append(Message.user("hi"))
        conv.append(Message.assistant("hello"))
        fmt = conv.to_llm_format()
        assert len(fmt) == 3
        assert fmt[0]["role"] == "system"
        assert fmt[1]["role"] == "user"
        assert fmt[2]["role"] == "assistant"

    def test_iteration(self):
        conv = Conversation()
        conv.append(Message.user("a"))
        conv.append(Message.user("b"))
        contents = [m.content for m in conv]
        assert contents == ["a", "b"]
