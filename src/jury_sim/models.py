"""Data contracts: the JSON every juror must return, and the recorded run.

Everything is frozen (immutable). A run grows by returning a *new* `RunRecord`
with one more round appended, never by mutating the old one, so any intermediate
state can be persisted, replayed and analysed. This is the same pattern as the
`DebateState` of the sibling project `12_angry_man_geopol`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

NUM_JURORS = 12
SCHEMA_VERSION = 1


class Vote(StrEnum):
    GUILTY = "guilty"
    NOT_GUILTY = "not_guilty"


class Verdict(StrEnum):
    GUILTY = "guilty"
    NOT_GUILTY = "not_guilty"
    HUNG = "hung"  # no unanimity when the last round ends


class VoteMode(StrEnum):
    """Whether jurors see who voted what (public, as in the film) or only the tally."""

    PUBLIC = "public"
    SECRET = "secret"


_VOTE_ALIASES = {
    "guilty": Vote.GUILTY,
    "coupable": Vote.GUILTY,
    "not_guilty": Vote.NOT_GUILTY,
    "not guilty": Vote.NOT_GUILTY,
    "not-guilty": Vote.NOT_GUILTY,
    "notguilty": Vote.NOT_GUILTY,
    "innocent": Vote.NOT_GUILTY,
    "non coupable": Vote.NOT_GUILTY,
    "non-coupable": Vote.NOT_GUILTY,
}


class JurorResponse(BaseModel):
    """Strict per-turn juror output. Unknown keys are ignored, known ones validated."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    statement: str = Field(..., min_length=1, max_length=4000)
    vote: Vote
    conviction: int = Field(..., ge=1, le=10)
    addressed_to: tuple[int, ...] = ()
    arguments: tuple[str, ...] = ()

    @field_validator("vote", mode="before")
    @classmethod
    def _normalise_vote(cls, value: object) -> object:
        if isinstance(value, str):
            key = value.strip().lower()
            if key in _VOTE_ALIASES:
                return _VOTE_ALIASES[key]
        return value

    @field_validator("conviction", mode="before")
    @classmethod
    def _round_conviction(cls, value: object) -> object:
        # Models sometimes answer 7.5 or "8"; accept and round, then range-check.
        if isinstance(value, str) and value.strip().replace(".", "", 1).isdigit():
            value = float(value)
        if isinstance(value, float):
            return round(value)
        return value

    @field_validator("addressed_to", mode="before")
    @classmethod
    def _clean_targets(cls, value: object) -> object:
        if value is None:
            return ()
        if isinstance(value, int | str):
            value = [value]
        targets: list[int] = []
        for item in value:  # type: ignore[union-attr]
            try:
                target = int(str(item).strip().lstrip("#").removeprefix("Juror ").strip())
            except ValueError:
                continue
            if 1 <= target <= NUM_JURORS and target not in targets:
                targets.append(target)
        return tuple(targets)

    @field_validator("arguments", mode="before")
    @classmethod
    def _clean_arguments(cls, value: object) -> object:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        return tuple(str(v) for v in value)  # type: ignore[union-attr]


TurnStatus = Literal["ok", "fallback_model", "parse_error", "call_error"]


class Turn(BaseModel):
    """One juror's recorded turn: the validated response plus what produced it."""

    model_config = ConfigDict(frozen=True)

    juror_id: int = Field(..., ge=1, le=NUM_JURORS)
    response: JurorResponse
    # Every raw backend output, in order (first try, then the correction retry).
    # This is what makes a run replayable without calling any model.
    attempts: tuple[str, ...] = ()
    model: str = ""
    status: TurnStatus = "ok"
    changed_vote: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Tally(BaseModel):
    model_config = ConfigDict(frozen=True)

    guilty: int
    not_guilty: int


class RoundRecord(BaseModel):
    """Round 0 is the initial vote; rounds 1..N are deliberation rounds."""

    model_config = ConfigDict(frozen=True)

    round_num: int = Field(..., ge=0)
    turns: tuple[Turn, ...]

    def votes(self) -> dict[int, Vote]:
        return {t.juror_id: t.response.vote for t in self.turns}

    def tally(self) -> Tally:
        votes = list(self.votes().values())
        return Tally(
            guilty=votes.count(Vote.GUILTY), not_guilty=votes.count(Vote.NOT_GUILTY)
        )

    def unanimous_vote(self) -> Vote | None:
        distinct = set(self.votes().values())
        return distinct.pop() if len(distinct) == 1 else None


class RunConfig(BaseModel):
    """Everything needed to re-run (or replay) a simulation."""

    model_config = ConfigDict(frozen=True)

    backend: str
    deliberation_rounds: int = Field(default=3, ge=0, le=50)
    vote_mode: VoteMode = VoteMode.PUBLIC
    stop_on_unanimity: bool = True
    jurors: tuple[int, ...] = tuple(range(1, NUM_JURORS + 1))
    models: dict[int, str] = Field(default_factory=dict)
    reasoning_effort: str | None = None
    temperature: float = 0.7
    max_tokens: int = 400
    context_rounds: int = Field(default=2, ge=1, description="Rounds shown in full.")
    seed: int = 0


class RunRecord(BaseModel):
    """A full run, serialised as the replayable JSON output."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = SCHEMA_VERSION
    run_id: str
    created_at: str
    config: RunConfig
    rounds: tuple[RoundRecord, ...] = ()
    verdict: Verdict | None = None

    def with_round(self, round_record: RoundRecord) -> RunRecord:
        return self.model_copy(update={"rounds": (*self.rounds, round_record)})

    def with_verdict(self, verdict: Verdict) -> RunRecord:
        return self.model_copy(update={"verdict": verdict})

    def not_guilty_trajectory(self) -> list[int]:
        """Number of not-guilty votes after each round (initial vote first)."""
        return [r.tally().not_guilty for r in self.rounds]
