"""Upstream 401/402/403 errors reach the client instead of a generic 500 / "try again"."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from litellm.exceptions import APIError

from nadirclaw.server import (
    ChatCompletionRequest,
    RateLimitExhausted,
    _call_litellm,
    _stream_with_fallback,
    _upstream_account_error,
)

KEY = "sk-or-v1-" + "a" * 48
LIMIT_BODY = json.dumps({"error": {"message": "Key limit reached", "code": "key_limit_reached"}})


def _api_error(status, message=LIMIT_BODY):
    return APIError(status_code=status, message=message, llm_provider="openai", model="gpt-4o")


def _request(stream=False):
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], stream=stream)


def test_extracts_status_and_json_message():
    assert _upstream_account_error(_api_error(402)) == (402, "Key limit reached (key_limit_reached)")


def test_redacts_keys_and_caps_length():
    status, msg = _upstream_account_error(_api_error(401, f"invalid key {KEY} " + "x " * 400))
    assert status == 401
    assert KEY not in msg and "sk-or" not in msg
    assert len(msg) <= 300


@pytest.mark.parametrize("error", [
    _api_error(500), _api_error(429), RateLimitExhausted("m"), ValueError("boom"),
])
def test_other_errors_are_not_account_errors(error):
    assert _upstream_account_error(error) is None


@pytest.mark.asyncio
async def test_402_mentioning_quota_is_not_a_rate_limit():
    err = _api_error(402, "monthly quota used up")
    with patch("litellm.acompletion", new_callable=AsyncMock, side_effect=err):
        with pytest.raises(APIError):
            await _call_litellm("gpt-4o", _request(), "openai")


@pytest.fixture
def client():
    from nadirclaw.server import app
    return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))


@patch("nadirclaw.server._call_with_fallback", new_callable=AsyncMock)
def test_non_streaming_returns_upstream_status(mock_fb, client):
    mock_fb.side_effect = _api_error(402)
    resp = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "upstream 402 test q7v1"}],
    })
    assert resp.status_code == 402
    assert "Key limit reached" in resp.json()["detail"]


@patch("nadirclaw.server._call_with_fallback", new_callable=AsyncMock)
def test_non_streaming_other_errors_stay_500(mock_fb, client):
    mock_fb.side_effect = _api_error(503, "upstream down")
    resp = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "upstream 503 test q7v2"}],
    })
    assert resp.status_code == 500
    assert "internal error" in resp.json()["detail"]


async def _stream_notice(error):
    async def _fail(model, request, provider):
        raise error
        yield  # pragma: no cover - makes this an async generator

    with patch("nadirclaw.server._dispatch_model_stream", side_effect=_fail), \
         patch("nadirclaw.server.settings") as s:
        s.FALLBACK_CHAIN = ["model-b"]
        s.get_tier_fallback_chain.return_value = ["model-b"]
        events = [e async for e in _stream_with_fallback("model-a", _request(True), None, {"tier": "simple"}, "r")]
    return json.loads(events[0]["data"])["choices"][0]["delta"]["content"]


@pytest.mark.asyncio
async def test_streaming_names_the_upstream_cause():
    notice = await _stream_notice(_api_error(402))
    assert "HTTP 402" in notice and "Key limit reached" in notice
    assert "try again shortly" not in notice


@pytest.mark.asyncio
async def test_streaming_other_errors_keep_generic_notice():
    assert "try again shortly" in await _stream_notice(_api_error(503))
