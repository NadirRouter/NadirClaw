"""Token accounting for Gemini thinking models.

Gemini reports thinking tokens in ``thoughts_token_count``, separately from
``candidates_token_count``. Both are billed as output, so the completion count
used for the budget, the usage block and the logs has to include them.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from nadirclaw.server import (
    ChatCompletionRequest,
    _call_gemini,
    _stream_gemini,
)

# usage_metadata of a gemini-2.5-flash call with default dynamic thinking
_USAGE = SimpleNamespace(
    prompt_token_count=12,
    candidates_token_count=40,
    thoughts_token_count=300,
    total_token_count=352,
)


def _request():
    return ChatCompletionRequest(
        model="auto", messages=[{"role": "user", "content": "hi"}]
    )


def _response():
    part = SimpleNamespace(text="Hello", thought=None, function_call=None)
    candidate = SimpleNamespace(
        finish_reason="STOP", content=SimpleNamespace(parts=[part])
    )
    return SimpleNamespace(candidates=[candidate], usage_metadata=_USAGE, text="Hello")


class _Models:
    def generate_content(self, **kwargs):
        return _response()

    def generate_content_stream(self, **kwargs):
        return iter([_response()])


def test_call_gemini_counts_thinking_tokens_as_completion():
    client = SimpleNamespace(models=_Models())
    with patch("nadirclaw.server._get_gemini_client", return_value=client):
        out = asyncio.run(_call_gemini("gemini-2.5-flash", _request(), "google"))
    assert out["prompt_tokens"] == 12
    assert out["completion_tokens"] == 340
    assert out["reasoning_tokens"] == 300


def test_stream_gemini_counts_thinking_tokens_as_completion():
    client = SimpleNamespace(models=_Models())

    async def collect():
        return [x async for x in _stream_gemini("gemini-2.5-flash", _request(), "google")]

    with patch("nadirclaw.server._get_gemini_client", return_value=client):
        items = asyncio.run(collect())
    usages = [u for _, u, _ in items if u]
    assert usages[-1] == {"prompt_tokens": 12, "completion_tokens": 340}
