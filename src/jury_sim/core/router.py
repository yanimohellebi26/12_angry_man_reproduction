"""Multi-provider LLM router on top of LiteLLM.

Ported from `12_angry_man_geopol/src/router/litellm_router.py`, with two changes:

- the agent-specific `SystemConfig` is replaced by a small `ModelSpec`, so the
  router knows nothing about jurors or geopolitics;
- the completion function is injectable, so tests run without LiteLLM installed
  and without network (`acompletion=fake`).

Responsibilities kept from the original: retries with exponential backoff
(default 3), skip straight to the fallback model on non-retryable errors (bad key,
bad request, unknown model), a per-provider concurrency cap (12 jurors firing at
once would trip free-tier rate limits) and per-call token and cost accounting.

Models named ``vertex/<model>`` (Gemini on Vertex AI) do not go through LiteLLM
but through `core.vertex`, a standard-library client, as in the sibling project
*Hémicycle 12*. Vertex serves Gemini from shared capacity and answers bursts with
short-lived 429s, so these models get a longer retry ladder.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from jury_sim.core.vertex import VERTEX_PREFIX, VertexClient

DEFAULT_PROVIDER_CONCURRENCY = 4
DEFAULT_TIMEOUT_S = 120.0
VERTEX_MIN_ATTEMPTS = 6
MAX_BACKOFF_S = 30.0

# A bad key, a bad request, an unknown model or a missing setting will not fix
# itself on retry. Matched by class name so the check works without importing LiteLLM.
_NON_RETRYABLE_NAMES = frozenset(
    {"AuthenticationError", "BadRequestError", "NotFoundError", "ConfigurationError"}
)

Completion = Callable[..., Awaitable[Any]]


class ModelSpec(BaseModel):
    """Which model answers for one agent, and how to call it."""

    model_config = ConfigDict(frozen=True)

    model: str  # LiteLLM id ("openai/gpt-4o-mini", "ollama/qwen2.5:7b") or "vertex/<gemini>"
    fallback_model: str | None = None
    json_mode: bool = True
    api_base: str | None = None  # e.g. an Ollama or vLLM endpoint
    # Thinking budget of reasoning models ("minimal", "low", "medium", "high").
    # Gemini 3.5 Flash thinks by default and can spend max_tokens before answering.
    reasoning_effort: str | None = None

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0] if "/" in self.model else "openai"


class CompletionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    used_fallback: bool = False
    retries: int = 0


class RouterError(RuntimeError):
    """Every candidate model (primary and fallback) failed."""


@runtime_checkable
class LLMRouter(Protocol):
    async def complete(
        self,
        spec: ModelSpec,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
    ) -> CompletionResult: ...


def _litellm_acompletion() -> Completion:
    try:
        import litellm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "The LLM backend needs LiteLLM: pip install -e '.[llm]'"
        ) from exc
    # Drop parameters a provider does not support (e.g. JSON mode) instead of failing.
    litellm.drop_params = True
    return litellm.acompletion


def _litellm_cost(response: Any) -> float:
    try:
        import litellm

        return float(litellm.completion_cost(completion_response=response) or 0.0)
    except Exception:
        return 0.0  # local models and unknown prices cost nothing we can measure


class LiteLLMRouter:
    """Concrete `LLMRouter`."""

    def __init__(
        self,
        *,
        acompletion: Completion | None = None,
        vertex: VertexClient | None = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
        timeout: float = DEFAULT_TIMEOUT_S,
        provider_concurrency: int = DEFAULT_PROVIDER_CONCURRENCY,
    ) -> None:
        self._acompletion = acompletion
        self._vertex = vertex
        self._max_retries = max(1, max_retries)
        self._base_delay = base_delay
        self._timeout = timeout
        self._provider_concurrency = provider_concurrency
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self.calls = 0
        self.tokens = 0
        self.cost_usd = 0.0

    def _completion(self) -> Completion:
        if self._acompletion is None:
            self._acompletion = _litellm_acompletion()
        return self._acompletion

    def _semaphore(self, provider: str) -> asyncio.Semaphore:
        if provider not in self._semaphores:
            self._semaphores[provider] = asyncio.Semaphore(self._provider_concurrency)
        return self._semaphores[provider]

    def _backoff(self, attempt: int) -> float:
        wait = self._base_delay * (2**attempt) + random.uniform(0, self._base_delay)
        return min(wait, MAX_BACKOFF_S)

    def _attempts(self, model: str) -> int:
        if model.startswith(VERTEX_PREFIX):
            return max(self._max_retries, VERTEX_MIN_ATTEMPTS)
        return self._max_retries

    async def complete(
        self,
        spec: ModelSpec,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
    ) -> CompletionResult:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        candidates = [(spec.model, False)]
        if spec.fallback_model and spec.fallback_model != spec.model:
            candidates.append((spec.fallback_model, True))

        retries = 0
        last_exc: Exception | None = None
        async with self._semaphore(spec.provider):
            for model, is_fallback in candidates:
                attempts = self._attempts(model)
                for attempt in range(attempts):
                    try:
                        response = await self._call(spec, model, messages, temperature, max_tokens)
                        return self._to_result(model, response, is_fallback, retries)
                    except Exception as exc:
                        last_exc = exc
                        if type(exc).__name__ in _NON_RETRYABLE_NAMES:
                            break  # go to the fallback model
                        if attempt < attempts - 1:
                            retries += 1
                            await asyncio.sleep(self._backoff(attempt))
        raise RouterError(
            f"all models failed ({spec.model} / {spec.fallback_model}): {last_exc}"
        ) from last_exc

    async def _call(
        self,
        spec: ModelSpec,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Any:
        if model.startswith(VERTEX_PREFIX):
            if self._vertex is None:
                self._vertex = VertexClient()
            return await self._vertex.acompletion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self._timeout,
                json_mode=spec.json_mode,
                reasoning_effort=spec.reasoning_effort,
            )
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self._timeout,
        }
        if spec.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if spec.api_base:
            kwargs["api_base"] = spec.api_base
        if spec.reasoning_effort:
            kwargs["reasoning_effort"] = spec.reasoning_effort
        return await self._completion()(**kwargs)

    def _to_result(
        self, model: str, response: Any, used_fallback: bool, retries: int
    ) -> CompletionResult:
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        known_cost = getattr(response, "cost_usd", None)  # set by the Vertex client
        cost = float(known_cost) if known_cost is not None else _litellm_cost(response)
        self.calls += 1
        self.tokens += input_tokens + output_tokens
        self.cost_usd += cost
        return CompletionResult(
            model=model,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            used_fallback=used_fallback,
            retries=retries,
        )
