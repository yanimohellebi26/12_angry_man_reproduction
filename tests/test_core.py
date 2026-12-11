"""Unit tests of the core: JSON extraction, response contract, prompts, router, baseline."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from fakes import answer, openai_response
from jury_sim.backends import HeuristicBackend
from jury_sim.core.json_extract import extract_json_object
from jury_sim.core.router import LiteLLMRouter, ModelSpec, RouterError
from jury_sim.jurors import PROFILES, TRIAL_RECORD, build_system_prompt, select_profiles
from jury_sim.models import JurorResponse, RoundRecord, RunConfig, Turn, Vote, VoteMode
from jury_sim.prompts import build_transcript, build_user_prompt
from jury_sim.simulation import parse_juror_response

# ------------------------------------------------------------------ JSON / contract


@pytest.mark.parametrize(
    "raw",
    [
        '{"statement": "ok", "vote": "guilty", "conviction": 7}',
        '<think>long reasoning {not json}</think>{"statement": "ok", "vote": "guilty", "conviction": 7}',
        'Sure! ```json\n{"statement": "ok", "vote": "guilty", "conviction": 7}\n``` Hope it helps.',
    ],
)
def test_extract_json_tolerates_think_tags_fences_and_prose(raw):
    assert extract_json_object(raw)["vote"] == "guilty"


@pytest.mark.parametrize("raw", ["", "   ", "no braces here", "[1, 2]", "{broken: json}"])
def test_extract_json_rejects_garbage(raw):
    with pytest.raises(ValueError):
        extract_json_object(raw)


def test_response_normalises_what_models_actually_send():
    response = parse_juror_response(
        '{"statement": "Fine.", "vote": "Not Guilty", "conviction": "7.6",'
        ' "addressed_to": ["Juror 3", 8, 8, 99, "x"], "arguments": "the knife", "extra": 1}'
    )
    assert response.vote is Vote.NOT_GUILTY
    assert response.conviction == 8
    assert response.addressed_to == (3, 8)
    assert response.arguments == ("the knife",)


@pytest.mark.parametrize(
    "payload",
    [
        {"statement": "x", "vote": "maybe", "conviction": 5},
        {"statement": "x", "vote": "guilty", "conviction": 11},
        {"statement": "", "vote": "guilty", "conviction": 5},
        {"vote": "guilty", "conviction": 5},
    ],
)
def test_response_rejects_invalid_answers(payload):
    with pytest.raises(ValidationError):
        JurorResponse.model_validate(payload)


# ------------------------------------------------------------------------ prompts


def _round(round_num: int, votes: dict[int, str]) -> RoundRecord:
    return RoundRecord(
        round_num=round_num,
        turns=tuple(
            Turn(juror_id=j, response=parse_juror_response(answer(v, statement=f"J{j} r{round_num}")))
            for j, v in votes.items()
        ),
    )


def test_prompts_never_name_the_film():
    """Spec risk R7: the models must simulate the jury, not recall the film."""
    texts = [build_system_prompt(p) for p in PROFILES]
    texts.append(build_user_prompt(1, 0, (), RunConfig(backend="x")))
    for text in texts:
        lowered = text.lower()
        for banned in ("angry men", "lumet", "henry fonda", "reginald rose", "1957"):
            assert banned not in lowered


def test_secret_vote_hides_individual_votes_but_shows_tally():
    history = (_round(0, {1: "guilty", 8: "not_guilty"}),)
    public = build_transcript(history, vote_mode=VoteMode.PUBLIC, context_rounds=2)
    secret = build_transcript(history, vote_mode=VoteMode.SECRET, context_rounds=2)
    assert "Juror 8 [votes not guilty]" in public
    assert "[votes" not in secret
    assert "1 guilty, 1 not guilty" in secret


def test_transcript_summarises_rounds_outside_the_window():
    history = tuple(_round(r, {1: "guilty", 8: "not_guilty"}) for r in range(4))
    text = build_transcript(history, vote_mode=VoteMode.PUBLIC, context_rounds=2)
    assert "J1 r0" not in text and "J1 r1" not in text  # summarised
    assert "J1 r2" in text and "J1 r3" in text  # in full
    assert text.count("(summary)") == 2


def test_system_prompt_contains_persona_and_trial_record():
    prompt = build_system_prompt(select_profiles([8])[0])
    assert prompt.startswith("You are Juror 8")
    assert TRIAL_RECORD.strip() in prompt


# ------------------------------------------------------------------------- router


def test_router_retries_transient_errors_then_succeeds():
    attempts = []

    async def flaky(**kwargs):
        attempts.append(kwargs)
        if len(attempts) < 3:
            raise TimeoutError("slow provider")
        return openai_response("{}", prompt_tokens=50, completion_tokens=10)

    router = LiteLLMRouter(acompletion=flaky, base_delay=0)
    spec = ModelSpec(model="ollama_chat/qwen", api_base="http://eco:11434", json_mode=False)
    result = asyncio.run(router.complete(spec, "sys", "user", temperature=0.2, max_tokens=99))
    assert result.retries == 2 and not result.used_fallback
    assert attempts[-1]["api_base"] == "http://eco:11434"
    assert "response_format" not in attempts[-1]
    assert attempts[-1]["messages"][0] == {"role": "system", "content": "sys"}
    assert router.calls == 1 and router.tokens == 60


def test_router_raises_when_every_model_fails():
    async def down(**kwargs):
        raise ConnectionError("no route")

    router = LiteLLMRouter(acompletion=down, base_delay=0, max_retries=2)
    spec = ModelSpec(model="openai/a", fallback_model="openai/b")
    with pytest.raises(RouterError, match="all models failed"):
        asyncio.run(router.complete(spec, "s", "u", temperature=0.7, max_tokens=10))


# ----------------------------------------------------------------------- baseline


def test_heuristic_backend_is_a_pure_function_of_seed_and_transcript():
    profiles = select_profiles(range(1, 13))
    history = (_round(0, {j: "not_guilty" if j == 8 else "guilty" for j in range(1, 13)}),)
    a = HeuristicBackend(profiles, seed=5)
    b = HeuristicBackend(profiles, seed=5)
    # Asking in a different order, or twice, must not change any belief.
    beliefs_a = [a.belief(p, history) for p in profiles]
    beliefs_b = [b.belief(p, history) for p in reversed(profiles)][::-1]
    assert beliefs_a == beliefs_b == [a.belief(p, history) for p in profiles]
    assert all(0.0 <= x <= 1.0 for x in beliefs_a)
