"""Tests for the LLM abstraction layer."""

from agentkit.core.llm import LLMClient, LLMConfig, TokenUsage, count_tokens


class TestLLMConfig:
    def test_defaults(self):
        config = LLMConfig()
        assert config.model == "gpt-4o-mini"
        assert config.temperature == 0.0
        assert config.max_tokens == 4096

    def test_custom(self):
        config = LLMConfig(model="claude-sonnet-4-20250514", temperature=0.7, max_tokens=8192)
        assert config.model == "claude-sonnet-4-20250514"
        assert config.temperature == 0.7


class TestTokenUsage:
    def test_total(self):
        usage = TokenUsage(prompt_tokens=100, completion_tokens=50)
        assert usage.total_tokens == 150


class TestLLMClient:
    def test_init_default_config(self):
        client = LLMClient()
        assert client.config.model == "gpt-4o-mini"
        assert client.total_usage.total_tokens == 0

    def test_init_custom_config(self):
        config = LLMConfig(model="gpt-4o")
        client = LLMClient(config)
        assert client.config.model == "gpt-4o"

    def test_build_params(self):
        from agentkit.core.message import Conversation, Message

        client = LLMClient(LLMConfig(model="gpt-4o", api_key="test-key"))
        conv = Conversation()
        conv.append(Message.user("hello"))

        tools = [{"type": "function", "function": {"name": "test", "parameters": {}}}]
        params = client._build_params(conv, tools=tools)

        assert params["model"] == "gpt-4o"
        assert params["api_key"] == "test-key"
        assert params["tools"] == tools
        assert params["tool_choice"] == "auto"
        assert len(params["messages"]) == 1

    def test_build_params_no_tools(self):
        from agentkit.core.message import Conversation, Message

        client = LLMClient()
        conv = Conversation()
        conv.append(Message.user("hello"))

        params = client._build_params(conv)
        assert "tools" not in params
        assert "tool_choice" not in params


class TestCountTokens:
    def test_basic(self):
        count = count_tokens("hello world")
        assert count > 0

    def test_empty(self):
        count = count_tokens("")
        assert count == 0

    def test_longer_text_has_more_tokens(self):
        short = count_tokens("hi")
        long = count_tokens("This is a much longer piece of text with many more words.")
        assert long > short
