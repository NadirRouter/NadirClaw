"""GPT-6 parameter rules in the LiteLLM request builders.

GPT-4.1 and GPT-4.1 mini shut down on 14 Jan 2027 and OpenAI names gpt-6-luna as
the replacement (#121). GPT-6 models reason by default and, while they reason,
reject temperature, top_p, top_logprobs and logprobs (LiteLLM raises
UnsupportedParamsError before sending). These tests pin that a call shaped for
GPT-4.1 stays valid: no client effort means "none" where the model supports it,
and a call that still reasons drops the params it rejects. Both the streaming and
the non-streaming builders are covered.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from nadirclaw.server import (
    ChatCompletionRequest,
    _apply_gpt6_reasoning_rules,
    _call_litellm,
    _stream_litellm,
)

TOOL = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
}


def _kwargs(**extra):
    return {"model": "gpt-6-luna", "messages": [], **extra}


def test_no_client_effort_gets_none_and_keeps_sampling():
    kw = _kwargs(temperature=0.7, top_p=0.9)
    _apply_gpt6_reasoning_rules("gpt-6-luna", kw)
    assert kw["reasoning_effort"] == "none"
    assert kw["temperature"] == 0.7
    assert kw["top_p"] == 0.9
    assert kw["allowed_openai_params"] == ["reasoning_effort"]


def test_client_effort_kept_and_rejected_params_dropped():
    kw = _kwargs(reasoning_effort="medium", temperature=0.7, top_p=0.9, logprobs=True, top_logprobs=2)
    _apply_gpt6_reasoning_rules("gpt-6-luna", kw)
    assert kw["reasoning_effort"] == "medium"
    for key in ("temperature", "top_p", "logprobs", "top_logprobs"):
        assert key not in kw


def test_model_without_none_drops_sampling_and_adds_no_effort():
    kw = _kwargs(temperature=0.2)
    _apply_gpt6_reasoning_rules("gpt-6.1-sol", kw)
    assert "reasoning_effort" not in kw
    assert "temperature" not in kw
    assert "allowed_openai_params" not in kw


def test_openai_prefix_is_recognised():
    kw = _kwargs(temperature=0.2)
    _apply_gpt6_reasoning_rules("openai/gpt-6-luna", kw)
    assert kw["reasoning_effort"] == "none"
    assert kw["temperature"] == 0.2


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-5.2", "claude-sonnet-5-5", "o3"])
def test_other_models_untouched(model):
    kw = _kwargs(temperature=0.2, top_p=0.9)
    _apply_gpt6_reasoning_rules(model, kw)
    assert kw == _kwargs(temperature=0.2, top_p=0.9)


def _request(**extra):
    return ChatCompletionRequest(
        model="auto",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=[TOOL],
        temperature=0.7,
        max_tokens=300,
        **extra,
    )


def _mock_response():
    msg = SimpleNamespace(content="Done", tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


@pytest.mark.asyncio
async def test_non_streaming_builder_applies_rules():
    with patch("nadirclaw.credentials.get_credential", return_value=None), patch(
        "litellm.acompletion", new_callable=AsyncMock
    ) as mock_comp:
        mock_comp.return_value = _mock_response()
        await _call_litellm("gpt-6-luna", _request(), "openai")

    sent = mock_comp.call_args[1]
    assert sent["reasoning_effort"] == "none"
    assert sent["temperature"] == 0.7
    assert sent["tools"] == [TOOL]
    assert sent["max_tokens"] == 300


@pytest.mark.asyncio
async def test_streaming_builder_applies_rules():
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)

        async def gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="Done", tool_calls=None, reasoning_content=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return gen()

    with patch("nadirclaw.credentials.get_credential", return_value=None), patch(
        "litellm.acompletion", side_effect=fake_acompletion
    ):
        async for _ in _stream_litellm("gpt-6-luna", _request(reasoning_effort="high"), "openai"):
            pass

    assert captured["reasoning_effort"] == "high"
    assert "temperature" not in captured
    assert captured["tools"] == [TOOL]
