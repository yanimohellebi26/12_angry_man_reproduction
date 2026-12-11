"""Who answers for a juror: an LLM, the offline heuristic baseline, or a recording.

All three return the *raw text* of a juror turn. The orchestrator parses it with
the same strict JSON contract whatever the source, so the heuristic baseline and
the replay exercise exactly the code path real LLM jurors go through.

- `LLMBackend`: one LiteLLM call per turn, through `core.router`.
- `HeuristicBackend`: a small, seeded social-influence model (no LLM). It is a
  baseline and a way to run the whole pipeline without any API key; its
  sentences are templates, not deliberation.
- `ReplayBackend`: serves the raw outputs stored in a run's JSON, so a recorded
  run can be re-executed identically without calling any model.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from jury_sim.core.router import LLMRouter, ModelSpec, RouterError
from jury_sim.film import PIVOT_KEYS
from jury_sim.jurors import JurorProfile
from jury_sim.models import RoundRecord, RunConfig, RunRecord, Turn, Vote


class BackendError(RuntimeError):
    """The backend could not produce any answer for this turn."""


@dataclass(frozen=True)
class TurnRequest:
    juror_id: int
    round_num: int
    attempt: int  # 0 = first try, 1 = JSON-correction retry
    system: str
    user: str
    history: tuple[RoundRecord, ...]
    config: RunConfig


@dataclass(frozen=True)
class BackendReply:
    raw: str
    model: str
    used_fallback: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Backend(Protocol):
    name: str

    async def respond(self, request: TurnRequest) -> BackendReply: ...


# --------------------------------------------------------------------------- LLM


class LLMBackend:
    name = "llm"

    def __init__(self, router: LLMRouter, specs: Mapping[int, ModelSpec]) -> None:
        self._router = router
        self._specs = dict(specs)

    async def respond(self, request: TurnRequest) -> BackendReply:
        spec = self._specs[request.juror_id]
        try:
            result = await self._router.complete(
                spec,
                request.system,
                request.user,
                temperature=request.config.temperature,
                max_tokens=request.config.max_tokens,
            )
        except RouterError as exc:
            raise BackendError(str(exc)) from exc
        return BackendReply(
            raw=result.content,
            model=result.model,
            used_fallback=result.used_fallback,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=result.cost_usd,
        )


# ------------------------------------------------------------------------ replay


class ReplayBackend:
    """Serves the recorded attempts of a run, in order."""

    name = "replay"

    def __init__(self, record: RunRecord) -> None:
        self._turns: dict[tuple[int, int], Turn] = {
            (rnd.round_num, turn.juror_id): turn for rnd in record.rounds for turn in rnd.turns
        }

    async def respond(self, request: TurnRequest) -> BackendReply:
        turn = self._turns.get((request.round_num, request.juror_id))
        if turn is None or request.attempt >= len(turn.attempts):
            raise BackendError(
                f"no recorded attempt {request.attempt} for juror {request.juror_id} "
                f"in round {request.round_num}"
            )
        last = request.attempt == len(turn.attempts) - 1
        # Token and cost totals are attributed to the last recorded attempt, so the
        # replayed run sums to exactly the recorded figures.
        return BackendReply(
            raw=turn.attempts[request.attempt],
            model=turn.model,
            used_fallback=turn.status == "fallback_model",
            input_tokens=turn.input_tokens if last else 0,
            output_tokens=turn.output_tokens if last else 0,
            cost_usd=turn.cost_usd if last else 0.0,
        )


# --------------------------------------------------------------------- heuristic

_DEFENCE_LINES: dict[str, str] = {
    "knife": "The shopkeeper said that knife was one of a kind, but nobody proved it. "
    "I'd bet you can find an identical knife in any pawnshop near that street.",
    "train_noise": "An elevated train was passing, and those trains roar. Could the old man "
    "really hear a shout, and recognise the voice, over that noise?",
    "old_man_timing": "The old man had a stroke and drags his leg. Could he really get to the "
    "door in fifteen seconds to see the boy on the stairs?",
    "eyesight": "That woman kept rubbing her nose, as people who wear glasses do. Nobody sleeps "
    "with glasses on, so what did she really see from her bed?",
    "alibi_stress": "He was questioned beside his father's body, hours after a beating. "
    "Who could remember a film's title under stress like that?",
    "threat_figure_of_speech": "'I'm going to kill you' - people say that a hundred times "
    "without meaning it. It's a figure of speech, not a confession.",
    "wound_angle": "The wound goes downward, but anyone who has handled a switchblade uses "
    "it underhand. And the boy is shorter than his father was.",
}

_PROSECUTION_LINES: dict[str, str] = {
    "old_man_testimony": "The old man heard him threaten his father and saw him run away.",
    "woman_testimony": "A woman saw him do it with her own eyes.",
    "knife_purchase": "He bought that knife the same evening and it ended up in his father's chest.",
    "weak_alibi": "His alibi is a joke: he can't even name the film he says he saw.",
    "record": "He has a record, knife fights included. Look at the facts.",
}

_UNSURE_OPENERS = (
    "I'm not sure, and a boy's life is at stake.",
    "I keep going over it and something doesn't fit.",
    "Maybe he did it, but I have a doubt.",
)


@dataclass(frozen=True)
class HeuristicParams:
    """Constants of the baseline, fixed before comparing with the film."""

    evidence_weight: float = 0.15  # belief drop per new defence argument heard
    social_weight: float = 0.10  # pull towards the majority of the others
    noise: float = 0.04  # std of the per-turn random shock
    initial_noise: float = 0.05
    raise_base: float = 0.35  # chance a not-guilty juror brings a new argument...
    raise_independence: float = 0.5  # ...plus this much times (1 - conformity)


@dataclass
class HeuristicBackend:
    """Seeded social-influence model of a jury (no LLM).

    Each juror holds a belief b in [0, 1] that the boy is guilty. The backend keeps
    no state: b is recomputed from the transcript and the seed at every turn, so
    jurors can answer in parallel and the same seed always gives the same run.
    At each round:

        b <- b + (1 - stubbornness) * (evidence + social) + noise
        evidence = -openness * evidence_weight * (new defence arguments last round)
        social   = -conformity * social_weight * (2 * share of others voting NG - 1)

    and the juror votes guilty when b >= 0.5. Jurors voting not guilty may raise
    one of the film's pivotal arguments not heard yet.
    """

    profiles: Sequence[JurorProfile]
    seed: int = 0
    params: HeuristicParams = field(default_factory=HeuristicParams)
    name: str = "heuristic"
    model: str = "heuristic-v1"

    def __post_init__(self) -> None:
        self._by_id = {p.juror_id: p for p in self.profiles}

    def _rng(self, juror_id: int, round_num: int, stream: int) -> random.Random:
        # One independent stream per (juror, round, purpose): 0 = belief noise, 1 = speech.
        return random.Random(
            self.seed * 1_000_003 + round_num * 1_009 + juror_id * 13 + stream
        )

    async def respond(self, request: TurnRequest) -> BackendReply:
        profile = self._by_id[request.juror_id]
        rng = self._rng(request.juror_id, request.round_num, 1)
        belief = self.belief(profile, request.history)
        vote = Vote.GUILTY if belief >= 0.5 else Vote.NOT_GUILTY
        conviction = min(10, max(1, round(abs(belief - 0.5) * 20)))
        statement, arguments, addressed = self._speak(profile, vote, request.history, rng)
        payload = {
            "statement": statement,
            "vote": vote.value,
            "conviction": conviction,
            "addressed_to": addressed,
            "arguments": arguments,
        }
        return BackendReply(raw=json.dumps(payload), model=self.model)

    def belief(self, profile: JurorProfile, history: Sequence[RoundRecord]) -> float:
        """Belief in guilt before speaking in round len(history)."""
        p, t, jid = self.params, profile.traits, profile.juror_id
        sign = 1 if profile.initial_leaning is Vote.GUILTY else -1
        noise0 = self._rng(jid, 0, 0).gauss(0, p.initial_noise)
        b = _clip(0.5 + sign * profile.initial_conviction / 20 + noise0)
        for r in range(1, len(history) + 1):
            seen = history[:r]  # what the juror has heard before speaking in round r
            new_args = _raised_arguments(seen[-1:]) - _raised_arguments(seen[:-1])
            others = [x for x in seen[-1].turns if x.juror_id != jid]
            ng_share = (
                sum(x.response.vote is Vote.NOT_GUILTY for x in others) / len(others)
                if others
                else 0.0
            )
            evidence = -t.openness * p.evidence_weight * len(new_args)
            social = -t.conformity * p.social_weight * (2 * ng_share - 1)
            shock = self._rng(jid, r, 0).gauss(0, p.noise)
            b = _clip(b + (1 - t.stubbornness) * (evidence + social) + shock)
        return b

    def _speak(
        self,
        profile: JurorProfile,
        vote: Vote,
        history: Sequence[RoundRecord],
        rng: random.Random,
    ) -> tuple[str, list[str], list[int]]:
        others = sorted({t.juror_id for r in history[-1:] for t in r.turns} - {profile.juror_id})
        addressed = [rng.choice(others)] if others else []
        if vote is Vote.GUILTY:
            key = rng.choice(sorted(_PROSECUTION_LINES))
            return _PROSECUTION_LINES[key], [key], addressed

        p = self.params
        unheard = [k for k in PIVOT_KEYS if k not in _raised_arguments(history)]
        chance = p.raise_base + p.raise_independence * (1 - profile.traits.conformity)
        if unheard and rng.random() < chance:
            key = rng.choice(unheard)
            return f"{rng.choice(_UNSURE_OPENERS)} {_DEFENCE_LINES[key]}", [key], addressed
        return rng.choice(_UNSURE_OPENERS) + " I vote not guilty for now.", [], addressed


def _raised_arguments(rounds: Sequence[RoundRecord]) -> set[str]:
    """Pivotal arguments (by key) already put forward by a not-guilty juror."""
    raised: set[str] = set()
    for rnd in rounds:
        for turn in rnd.turns:
            if turn.response.vote is Vote.NOT_GUILTY:
                raised.update(a for a in turn.response.arguments if a in PIVOT_KEYS)
    return raised


def _clip(value: float) -> float:
    return min(1.0, max(0.0, value))
