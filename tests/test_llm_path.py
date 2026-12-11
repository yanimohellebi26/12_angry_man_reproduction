"""The real LLM code path (router -> backend -> orchestrator), with a fake completion function."""

from __future__ import annotations

import asyncio

from fakes import answer, juror_and_round, openai_response
from jury_sim.backends import LLMBackend
from jury_sim.core.router import LiteLLMRouter, ModelSpec
from jury_sim.models import RunConfig, Verdict
from jury_sim.simulation import JuryOrchestrator, replay


class AuthenticationError(Exception):
    """Same class name as LiteLLM's: must skip retries and go to the fallback model."""


def _run(specs: dict[int, ModelSpec], fake, rounds: int = 2):
    router = LiteLLMRouter(acompletion=fake, base_delay=0)
    config = RunConfig(
        backend="llm", deliberation_rounds=rounds, models={j: s.model for j, s in specs.items()}
    )
    record = asyncio.run(JuryOrchestrator(LLMBackend(router, specs), config).run())
    return record, router


def test_llm_run_with_think_tags_fences_correction_and_fallback():
    calls: list[dict] = []

    async def fake(**kwargs):
        calls.append(kwargs)
        if kwargs["model"] == "bad/model":
            raise AuthenticationError("invalid key")
        juror, rnd = juror_and_round(kwargs["messages"][1]["content"])
        if juror == 3 and rnd == 1 and "previous answer" not in kwargs["messages"][1]["content"]:
            return openai_response("I refuse to talk in JSON.")
        vote = "not guilty" if juror == 8 or (juror == 9 and rnd >= 1) else "guilty"
        body = answer(vote, statement=f"Juror {juror} speaking.", addressed_to=[8])
        return openai_response(f"<think>let me think</think>\n```json\n{body}\n```")

    specs = {
        j: ModelSpec(model="bad/model" if j == 5 else "openai/fake-mini",
                     fallback_model="ollama/fallback")
        for j in range(1, 13)
    }
    record, router = _run(specs, fake)

    assert record.not_guilty_trajectory() == [1, 2, 2]
    assert record.verdict is Verdict.HUNG
    juror3 = next(t for t in record.rounds[1].turns if t.juror_id == 3)
    assert juror3.status == "ok" and len(juror3.attempts) == 2  # one correction retry
    juror5 = next(t for t in record.rounds[0].turns if t.juror_id == 5)
    assert juror5.status == "fallback_model" and juror5.model == "ollama/fallback"
    assert all(c["response_format"] == {"type": "json_object"} for c in calls)
    assert router.tokens == 120 * router.calls

    # The recorded raw outputs are enough to re-execute the run identically.
    assert asyncio.run(replay(record)).model_dump() == record.model_dump()


def test_router_down_keeps_previous_vote():
    async def fake(**kwargs):
        juror, rnd = juror_and_round(kwargs["messages"][1]["content"])
        if juror == 8 and rnd == 1:
            raise TimeoutError("provider down")
        return openai_response(answer("not guilty" if juror == 8 else "guilty"))

    specs = {j: ModelSpec(model="openai/fake-mini") for j in range(1, 13)}
    record, _ = _run(specs, fake, rounds=1)
    juror8 = next(t for t in record.rounds[1].turns if t.juror_id == 8)
    assert juror8.status == "call_error"
    assert juror8.response.vote.value == "not_guilty"  # previous vote kept, not invented
    assert record.not_guilty_trajectory() == [1, 1]
