"""Test fakes: OpenAI-shaped responses and a scripted backend. No network, no LLM."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from types import SimpleNamespace

from jury_sim.backends import BackendReply, TurnRequest

_JUROR_RE = re.compile(r"You are Juror (\d+)\.")
_ROUND_RE = re.compile(r"Deliberation round (\d+) of")


def juror_and_round(user_prompt: str) -> tuple[int, int]:
    """Recover (juror, round) from a user prompt, as a real model would see it."""
    juror = int(_JUROR_RE.search(user_prompt).group(1))
    match = _ROUND_RE.search(user_prompt)
    return juror, int(match.group(1)) if match else 0


def answer(vote: str, *, statement: str = "I have thought about it.", conviction: int = 7,
           addressed_to: list[int] | None = None, arguments: list[str] | None = None) -> str:
    return json.dumps({
        "statement": statement,
        "vote": vote,
        "conviction": conviction,
        "addressed_to": addressed_to or [],
        "arguments": arguments or [],
    })


def openai_response(content: str, prompt_tokens: int = 100, completion_tokens: int = 20):
    message = SimpleNamespace(content=content)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class ScriptedBackend:
    """Backend driven by a function (juror, round, attempt) -> raw text or exception."""

    name = "scripted"

    def __init__(self, script: Callable[[int, int, int], str | Exception]) -> None:
        self._script = script
        self.requests: list[TurnRequest] = []

    async def respond(self, request: TurnRequest) -> BackendReply:
        self.requests.append(request)
        raw = self._script(request.juror_id, request.round_num, request.attempt)
        if isinstance(raw, Exception):
            raise raw
        return BackendReply(raw=raw, model="scripted-model", input_tokens=10, output_tokens=5)
