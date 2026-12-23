"""Unit tests for AgentLoop parallel tool_calls and deadline warning serialization."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.agent_loop.llm_agent import AgentLoop
from src.llm.base import LLMMessage, LLMToolResponse, ProviderName, ToolCall
from src.llm.openai import _build_openai_messages


class _RecordingGateway:
    """Fake gateway that records conversation snapshots on every turn."""

    def __init__(self, responses: list[LLMToolResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []

    def complete_with_tools(self, *, messages: list[LLMMessage], **kwargs):
        self.calls.append(list(messages))
        return self._responses.pop(0)


@pytest.mark.anyio
async def test_penultimate_turn_parallel_tool_calls_has_no_orphan_tool_call_id():
    """Penultimate turn warning must use a text block, not a fake tool_result."""
    turn1_response = LLMToolResponse(
        text=None,
        tool_calls=[
            ToolCall(id="call_1", name="get_quote", input={"symbol": "600519"}),
            ToolCall(id="call_2", name="get_news", input={"symbol": "600519"}),
        ],
        stop_reason="tool_use",
        provider=ProviderName.DEEPSEEK,
        model="deepseek-flash",
        raw_assistant_content=[
            {
                "type": "reasoning_content",
                "reasoning_content": "Fetch quote and news in parallel.",
            },
            {
                "type": "tool_use",
                "id": "call_1",
                "name": "get_quote",
                "input": {"symbol": "600519"},
            },
            {
                "type": "tool_use",
                "id": "call_2",
                "name": "get_news",
                "input": {"symbol": "600519"},
            },
        ],
    )
    turn2_response = LLMToolResponse(
        text="Hold 600519.",
        tool_calls=[],
        stop_reason="end_turn",
        provider=ProviderName.DEEPSEEK,
        model="deepseek-flash",
    )

    gateway = _RecordingGateway([turn1_response, turn2_response])

    async def fake_executor(name: str, inp: dict) -> str:
        return f'{{"tool": "{name}", "symbol": "{inp["symbol"]}"}}'

    # max_turns=2 -> turn 1 is penultimate (turn == max_turns - 1)
    loop = AgentLoop(gateway=gateway, tool_executor=fake_executor, max_turns=2)
    result = await loop.run([LLMMessage(role="user", content="Evaluate 600519")])

    assert result.text == "Hold 600519."
    assert len(gateway.calls) == 2

    turn2_messages = gateway.calls[1]
    user_blocks = turn2_messages[-1].content
    assert isinstance(user_blocks, list)
    assert [b["type"] for b in user_blocks] == ["tool_result", "tool_result", "text"]
    assert all(b.get("tool_use_id") != "system_deadline" for b in user_blocks)

    # Verify OpenAI / DeepSeek serialization has zero orphan tool_call_ids
    openai_messages = _build_openai_messages(turn2_messages)
    assistant_msgs = [m for m in openai_messages if m["role"] == "assistant"]
    tool_msgs = [m for m in openai_messages if m["role"] == "tool"]

    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["reasoning_content"] == "Fetch quote and news in parallel."
    assistant_ids = [tc["id"] for tc in assistant_msgs[0]["tool_calls"]]
    tool_ids = [m["tool_call_id"] for m in tool_msgs]
    assert assistant_ids == ["call_1", "call_2"]
    assert tool_ids == ["call_1", "call_2"]
    assert set(tool_ids) - set(assistant_ids) == set()
    assert openai_messages[-1]["role"] == "user"
    assert "下一轮是最后一轮" in openai_messages[-1]["content"]

    # Verify Anthropic serialization keeps tool_result + text blocks cleanly
    # and strips OpenAI/DeepSeek-only reasoning_content blocks
    with patch("src.llm.anthropic.anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.messages.create.return_value = MagicMock(
            content=[MagicMock(type="text", text="Done")],
            stop_reason="end_turn",
            usage=MagicMock(input_tokens=10, output_tokens=5),
        )
        from src.llm.anthropic import AnthropicProvider

        anthropic_provider = AnthropicProvider(api_key="sk-ant-test")
        anthropic_provider.complete_with_tools(turn2_messages, tools=[])

        sent = mock_client.messages.create.call_args.kwargs["messages"]
        assert [m["role"] for m in sent] == ["user", "assistant", "user"]
        assert all(b["type"] != "reasoning_content" for b in sent[1]["content"])
        assert [b["type"] for b in sent[2]["content"]] == [
            "tool_result",
            "tool_result",
            "text",
        ]
