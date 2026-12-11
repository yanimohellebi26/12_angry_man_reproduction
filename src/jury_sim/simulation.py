"""The jury orchestrator: initial vote, deliberation rounds, verdict.

Adapted from the debate orchestrator of `12_angry_man_geopol`
(`src/orchestrator/debate.py`): all jurors of a round answer in parallel (each
sees the transcript of the previous rounds), every answer is validated against
the strict JSON contract with one correction retry, a juror whose answer stays
unusable keeps his previous vote instead of crashing the run, and state is
immutable (each round returns a new `RunRecord`).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from pydantic import ValidationError

from jury_sim.backends import Backend, BackendError, BackendReply, ReplayBackend, TurnRequest
from jury_sim.core.json_extract import extract_json_object
from jury_sim.jurors import JurorProfile, build_system_prompt, select_profiles
from jury_sim.models import (
    JurorResponse,
    RoundRecord,
    RunConfig,
    RunRecord,
    Turn,
    TurnStatus,
    Verdict,
    Vote,
)
from jury_sim.prompts import CORRECTION, build_user_prompt

UNUSABLE_STATEMENT = "(no usable answer: keeps the previous vote)"


def parse_juror_response(raw: str) -> JurorResponse:
    """Extract and validate one juror answer. Raises ValueError or ValidationError."""
    return JurorResponse.model_validate(extract_json_object(raw))


def decide_verdict(rounds: Sequence[RoundRecord]) -> Verdict:
    """Unanimity in the last round decides; anything else is a hung jury."""
    if not rounds:
        return Verdict.HUNG
    unanimous = rounds[-1].unanimous_vote()
    if unanimous is None:
        return Verdict.HUNG
    return Verdict.GUILTY if unanimous is Vote.GUILTY else Verdict.NOT_GUILTY


class JuryOrchestrator:
    def __init__(
        self,
        backend: Backend,
        config: RunConfig,
        *,
        run_id: str | None = None,
        created_at: str | None = None,
    ) -> None:
        self._backend = backend
        self._config = config
        self._profiles: tuple[JurorProfile, ...] = select_profiles(config.jurors)
        self._system = {p.juror_id: build_system_prompt(p) for p in self._profiles}
        self._run_id = run_id or uuid.uuid4().hex[:12]
        self._created_at = created_at or datetime.now(UTC).isoformat(timespec="seconds")

    async def run(self, on_round: Callable[[RoundRecord], None] | None = None) -> RunRecord:
        record = RunRecord(run_id=self._run_id, created_at=self._created_at, config=self._config)
        for round_num in range(self._config.deliberation_rounds + 1):
            round_record = await self._run_round(record.rounds, round_num)
            record = record.with_round(round_record)
            if on_round is not None:
                on_round(round_record)
            if self._config.stop_on_unanimity and round_record.unanimous_vote() is not None:
                break
        return record.with_verdict(decide_verdict(record.rounds))

    async def _run_round(
        self, history: tuple[RoundRecord, ...], round_num: int
    ) -> RoundRecord:
        turns = await asyncio.gather(
            *(self._turn(profile, history, round_num) for profile in self._profiles)
        )
        return RoundRecord(round_num=round_num, turns=tuple(turns))

    async def _turn(
        self, profile: JurorProfile, history: tuple[RoundRecord, ...], round_num: int
    ) -> Turn:
        jid = profile.juror_id
        previous = history[-1].votes().get(jid) if history else None
        user = build_user_prompt(jid, round_num, history, self._config)

        replies: list[BackendReply] = []
        status: TurnStatus = "parse_error"
        response: JurorResponse | None = None
        for attempt in range(2):  # first try + one JSON-correction retry
            request = TurnRequest(
                juror_id=jid,
                round_num=round_num,
                attempt=attempt,
                system=self._system[jid],
                user=user if attempt == 0 else user + CORRECTION,
                history=history,
                config=self._config,
            )
            try:
                reply = await self._backend.respond(request)
            except BackendError:
                status = "call_error"
                break  # the model chain is down; a correction prompt will not help
            replies.append(reply)
            try:
                response = parse_juror_response(reply.raw)
            except (ValueError, ValidationError):
                continue
            status = "fallback_model" if reply.used_fallback else "ok"
            break

        if response is None:
            # Keep the juror's previous vote (or opening position) rather than
            # inventing one, so a single bad answer cannot flip the tally.
            response = JurorResponse(
                statement=UNUSABLE_STATEMENT,
                vote=previous or profile.initial_leaning,
                conviction=5,
            )
        return Turn(
            juror_id=jid,
            response=response,
            attempts=tuple(r.raw for r in replies),
            model=replies[-1].model if replies else self._config.models.get(jid, ""),
            status=status,
            changed_vote=previous is not None and response.vote is not previous,
            input_tokens=sum(r.input_tokens for r in replies),
            output_tokens=sum(r.output_tokens for r in replies),
            cost_usd=sum(r.cost_usd for r in replies),
        )


def run_sync(orchestrator: JuryOrchestrator, **kwargs) -> RunRecord:
    return asyncio.run(orchestrator.run(**kwargs))


async def replay(record: RunRecord) -> RunRecord:
    """Re-execute a recorded run from its stored raw outputs (no model is called)."""
    orchestrator = JuryOrchestrator(
        ReplayBackend(record),
        record.config,
        run_id=record.run_id,
        created_at=record.created_at,
    )
    return await orchestrator.run()
