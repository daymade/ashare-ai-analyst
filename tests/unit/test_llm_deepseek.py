"""Unit tests for DeepSeekProvider token limits and reasoning_content handling."""

from unittest.mock import MagicMock, patch

import pytest

from src.llm.base import LLMMessage, ProviderName


@pytest.fixture
def mock_deepseek_sdk():
    """Mock openai.OpenAI used by DeepSeekProvider."""
    with patch("src.llm.deepseek.openai.OpenAI") as mock_ds_cls:
        mock_client = MagicMock()
        mock_ds_cls.return_value = mock_client
        yield mock_client


class TestDeepSeekProvider:
    """Tests for DeepSeekProvider max_tokens bounds and multi-turn reasoning."""

    def test_deepseek_chat_capped_at_8192(self, mock_deepseek_sdk):
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="ok"))]
        resp.usage = MagicMock(prompt_tokens=10, completion_tokens=5)
        mock_deepseek_sdk.chat.completions.create.return_value = resp

        from src.llm.deepseek import DeepSeekProvider

        provider = DeepSeekProvider(api_key="sk-test-key")
        provider.complete(
            [LLMMessage(role="user", content="hi")],
            model="deepseek-chat",
            max_tokens=16384,
        )

        kwargs = mock_deepseek_sdk.chat.completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 8192
        assert provider.provider_name == ProviderName.DEEPSEEK

    @pytest.mark.parametrize("model", ["deepseek-reasoner", "deepseek-flash"])
    def test_thinking_models_allow_above_8192_and_enforce_floor(
        self, mock_deepseek_sdk, model
    ):
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="ok"))]
        resp.usage = MagicMock(prompt_tokens=10, completion_tokens=5)
        mock_deepseek_sdk.chat.completions.create.return_value = resp

        from src.llm.deepseek import DeepSeekProvider

        provider = DeepSeekProvider(api_key="sk-test-key")

        # Allows > 8192 up to 65536
        provider.complete(
            [LLMMessage(role="user", content="hi")],
            model=model,
            max_tokens=32768,
        )
        assert (
            mock_deepseek_sdk.chat.completions.create.call_args.kwargs["max_tokens"]
            == 32768
        )

        # Clamps above 65536
        provider.complete(
            [LLMMessage(role="user", content="hi")],
            model=model,
            max_tokens=100000,
        )
        assert (
            mock_deepseek_sdk.chat.completions.create.call_args.kwargs["max_tokens"]
            == 65536
        )

        # Enforces minimum floor of 4096
        provider.complete(
            [LLMMessage(role="user", content="hi")],
            model=model,
            max_tokens=512,
        )
        assert (
            mock_deepseek_sdk.chat.completions.create.call_args.kwargs["max_tokens"]
            == 4096
        )

    def test_complete_with_tools_passes_high_max_tokens_and_reasoning_roundtrip(
        self, mock_deepseek_sdk
    ):
        tc = MagicMock()
        tc.id = "call_ds_1"
        tc.function.name = "get_quote"
        tc.function.arguments = '{"symbol": "600519"}'

        first_msg = MagicMock()
        first_msg.content = ""
        first_msg.reasoning_content = "Checking quote first."
        first_msg.tool_calls = [tc]

        first_resp = MagicMock(
            choices=[MagicMock(message=first_msg, finish_reason="tool_calls")],
            usage=MagicMock(prompt_tokens=40, completion_tokens=30),
        )

        second_msg = MagicMock()
        second_msg.content = "Final conclusion"
        second_msg.reasoning_content = "Now summarizing."
        second_msg.tool_calls = None

        second_resp = MagicMock(
            choices=[MagicMock(message=second_msg, finish_reason="stop")],
            usage=MagicMock(prompt_tokens=80, completion_tokens=20),
        )

        mock_deepseek_sdk.chat.completions.create.side_effect = [
            first_resp,
            second_resp,
        ]

        from src.llm.deepseek import DeepSeekProvider

        provider = DeepSeekProvider(
            api_key="sk-test-key", default_model="deepseek-flash"
        )
        r1 = provider.complete_with_tools(
            [LLMMessage(role="user", content="Check 600519")],
            tools=[
                {
                    "name": "get_quote",
                    "description": "Get stock quote",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            model="deepseek-flash",
            max_tokens=16384,
        )

        assert (
            mock_deepseek_sdk.chat.completions.create.call_args.kwargs["max_tokens"]
            == 16384
        )
        assert r1.raw_assistant_content is not None

        r2 = provider.complete_with_tools(
            [
                LLMMessage(role="user", content="Check 600519"),
                LLMMessage(role="assistant", content=r1.raw_assistant_content),
                LLMMessage(
                    role="user",
                    content=[
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_ds_1",
                            "content": '{"price": 1500}',
                        }
                    ],
                ),
            ],
            tools=[],
            model="deepseek-flash",
            max_tokens=16384,
        )

        assert r2.text == "Final conclusion"
        sent_messages = mock_deepseek_sdk.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        assert sent_messages[1]["reasoning_content"] == "Checking quote first."
        assert sent_messages[2] == {
            "role": "tool",
            "tool_call_id": "call_ds_1",
            "content": '{"price": 1500}',
        }
