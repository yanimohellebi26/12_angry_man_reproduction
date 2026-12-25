"""Gemini on Vertex AI, with the standard library only (no Google SDK, no LiteLLM).

Models are named ``vertex/<model>``, e.g. ``vertex/gemini-3.5-flash``. The call
is Vertex's ``generateContent`` with an express-mode API key in the
``x-goog-api-key`` header, read from the environment (or `.env`):

    VERTEX_API_KEY    the key (never logged, never stored in a run)
    VERTEX_PROJECT    Google Cloud project id
    VERTEX_LOCATION   default "global", the only location serving Gemini 3.x

The answer is returned in the shape of an OpenAI/LiteLLM response
(``choices[0].message.content``, ``usage.prompt_tokens``,
``usage.completion_tokens``) plus a ``cost_usd`` attribute, so the router treats
it like any other model. Errors carry LiteLLM's class names, so the router's
retry rules apply unchanged: a bad key or request is not retried, a 429 or a 5xx
is.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

VERTEX_PREFIX = "vertex/"

# USD per token (input, output). Output includes thinking tokens. Source: LiteLLM's
# price table for gemini/<model> (Google's list price), December 2026.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (1.5e-6, 9e-6),
    "gemini-3.5-flash-lite": (0.3e-6, 2.5e-6),
    "gemini-3.1-flash-lite": (0.25e-6, 1.5e-6),
}

# (url, headers, body, timeout) -> (HTTP status, response body)
Post = Callable[[str, Mapping[str, str], bytes, float], tuple[int, bytes]]


class VertexError(RuntimeError):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


class ConfigurationError(VertexError):
    """Missing key or project: retrying cannot fix it."""


class AuthenticationError(VertexError):
    pass


class BadRequestError(VertexError):
    pass


class NotFoundError(VertexError):
    pass


class RateLimitError(VertexError):
    pass


class ServiceUnavailableError(VertexError):
    pass


_ERRORS_BY_STATUS: dict[int, type[VertexError]] = {
    400: BadRequestError,
    401: AuthenticationError,
    403: AuthenticationError,
    404: NotFoundError,
    429: RateLimitError,
}


@dataclass(frozen=True)
class VertexSettings:
    api_key: str
    project: str
    location: str = "global"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> VertexSettings:
        env = os.environ if env is None else env
        key, project = env.get("VERTEX_API_KEY", ""), env.get("VERTEX_PROJECT", "")
        if not key or not project:
            raise ConfigurationError("vertex/ models need VERTEX_API_KEY and VERTEX_PROJECT")
        return cls(api_key=key, project=project, location=env.get("VERTEX_LOCATION") or "global")

    def url(self, model: str) -> str:
        host = (
            "aiplatform.googleapis.com"
            if self.location == "global"
            else f"{self.location}-aiplatform.googleapis.com"
        )
        return (
            f"https://{host}/v1/projects/{self.project}/locations/{self.location}"
            f"/publishers/google/models/{model}:generateContent"
        )


def _urllib_post(url: str, headers: Mapping[str, str], body: bytes, timeout: float):
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def build_request(
    messages: Sequence[Mapping[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    """`generateContent` body from OpenAI-style chat messages."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
        if m["role"] != "system"
    ]
    generation: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if json_mode:
        generation["responseMimeType"] = "application/json"
    if reasoning_effort:
        generation["thinkingConfig"] = {"thinkingLevel": reasoning_effort.upper()}
    body: dict[str, Any] = {"contents": contents, "generationConfig": generation}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def parse_response(model: str, payload: Mapping[str, Any]) -> SimpleNamespace:
    """OpenAI-shaped response from a `generateContent` answer."""
    candidates = payload.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
    # Thought summaries are only sent on request; skip them if they ever are.
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    meta = payload.get("usageMetadata") or {}
    prompt_tokens = int(meta.get("promptTokenCount", 0) or 0)
    completion_tokens = int(meta.get("candidatesTokenCount", 0) or 0) + int(
        meta.get("thoughtsTokenCount", 0) or 0
    )
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        cost_usd=prompt_tokens * price_in + completion_tokens * price_out,
        finish_reason=candidates[0].get("finishReason") if candidates else None,
    )


class VertexClient:
    """`acompletion`-like entry point for ``vertex/<model>`` ids."""

    def __init__(self, settings: VertexSettings | None = None, post: Post | None = None) -> None:
        self._settings = settings
        self._post = post or _urllib_post

    def settings(self) -> VertexSettings:
        if self._settings is None:
            self._settings = VertexSettings.from_env()
        return self._settings

    async def acompletion(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
        json_mode: bool = True,
        reasoning_effort: str | None = None,
    ) -> SimpleNamespace:
        settings = self.settings()
        name = model.removeprefix(VERTEX_PREFIX)
        body = build_request(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            reasoning_effort=reasoning_effort,
        )
        headers = {"Content-Type": "application/json", "x-goog-api-key": settings.api_key}
        status, raw = await asyncio.to_thread(
            self._post, settings.url(name), headers, json.dumps(body).encode(), timeout
        )
        if status != 200:
            error = _ERRORS_BY_STATUS.get(status, ServiceUnavailableError)
            raise error(f"Vertex AI HTTP {status}: {_error_message(raw)}", status)
        return parse_response(name, json.loads(raw))


def _error_message(raw: bytes) -> str:
    try:
        return str(json.loads(raw)["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError):
        return raw[:300].decode("utf-8", "replace")
