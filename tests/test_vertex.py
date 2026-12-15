"""Gemini on Vertex AI: request body, response parsing and retry rules. No network."""

from __future__ import annotations

import asyncio
import json

import pytest

from jury_sim.core.router import LiteLLMRouter, ModelSpec, RouterError
from jury_sim.core.vertex import (
    ConfigurationError,
    VertexClient,
    VertexSettings,
    build_request,
)
from jury_sim.storage import load_mapping

SETTINGS = VertexSettings(api_key="test-key", project="demo-project")
MESSAGES = [{"role": "system", "content": "You are a juror."}, {"role": "user", "content": "Vote."}]


def _ok(text: str = '{"vote": "guilty"}') -> tuple[int, bytes]:
    payload = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 80,
                          "thoughtsTokenCount": 20},
    }
    return 200, json.dumps(payload).encode()


def _error(status: int) -> tuple[int, bytes]:
    return status, json.dumps({"error": {"code": status, "message": "nope"}}).encode()


class FakePost:
    def __init__(self, *replies: tuple[int, bytes]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, dict, dict]] = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, dict(headers), json.loads(body)))
        return self.replies.pop(0)


def _complete(router: LiteLLMRouter, spec: ModelSpec):
    return asyncio.run(router.complete(spec, "You are a juror.", "Vote.",
                                       temperature=0.7, max_tokens=400))


def test_request_body_maps_system_json_mode_and_thinking_level():
    body = build_request(MESSAGES, temperature=0.7, max_tokens=400, json_mode=True,
                         reasoning_effort="minimal")
    assert body["systemInstruction"] == {"parts": [{"text": "You are a juror."}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Vote."}]}]
    assert body["generationConfig"] == {
        "temperature": 0.7,
        "maxOutputTokens": 400,
        "responseMimeType": "application/json",
        "thinkingConfig": {"thinkingLevel": "MINIMAL"},
    }


def test_client_calls_vertex_and_returns_openai_shaped_answer():
    post = FakePost(_ok())
    response = asyncio.run(VertexClient(SETTINGS, post).acompletion(
        model="vertex/gemini-3.5-flash", messages=MESSAGES, temperature=0.7,
        max_tokens=400, timeout=10))
    url, headers, _ = post.calls[0]
    assert url == ("https://aiplatform.googleapis.com/v1/projects/demo-project/locations/global"
                   "/publishers/google/models/gemini-3.5-flash:generateContent")
    assert headers["x-goog-api-key"] == "test-key"
    assert response.choices[0].message.content == '{"vote": "guilty"}'
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (1000, 100)
    assert response.cost_usd == pytest.approx(1000 * 1.5e-6 + 100 * 9e-6)


def test_router_retries_rate_limits_then_counts_tokens_and_cost():
    post = FakePost(_error(429), _error(503), _ok())
    router = LiteLLMRouter(vertex=VertexClient(SETTINGS, post), base_delay=0)
    result = _complete(router, ModelSpec(model="vertex/gemini-3.5-flash",
                                         reasoning_effort="minimal"))
    assert result.retries == 2 and len(post.calls) == 3
    assert result.model == "vertex/gemini-3.5-flash"
    assert router.tokens == 1100 and router.cost_usd == pytest.approx(0.0024)


def test_router_does_not_retry_a_bad_key_and_goes_to_the_fallback():
    post = FakePost(_error(403), _ok())
    router = LiteLLMRouter(vertex=VertexClient(SETTINGS, post), base_delay=0)
    result = _complete(router, ModelSpec(model="vertex/gemini-3.5-flash",
                                         fallback_model="vertex/gemini-3.5-flash-lite"))
    assert result.used_fallback and result.retries == 0 and len(post.calls) == 2


def test_missing_settings_fail_fast_without_calling(monkeypatch):
    monkeypatch.delenv("VERTEX_API_KEY", raising=False)
    monkeypatch.delenv("VERTEX_PROJECT", raising=False)
    post = FakePost()
    router = LiteLLMRouter(vertex=VertexClient(post=post), base_delay=0)
    with pytest.raises(RouterError) as info:
        _complete(router, ModelSpec(model="vertex/gemini-3.5-flash"))
    assert isinstance(info.value.__cause__, ConfigurationError)
    assert post.calls == []


def test_mapping_carries_the_reasoning_effort():
    specs = load_mapping([1, 8], model="vertex/gemini-3.5-flash", reasoning_effort="minimal")
    assert {s.reasoning_effort for s in specs.values()} == {"minimal"}
