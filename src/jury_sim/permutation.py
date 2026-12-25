"""Does the result depend on one model? Several models, permuted between the seats.

Design (`permuted_models`): the seeds are grouped in blocks of k = number of
models. Each block shuffles the twelve seats, deals the models over them in turn,
then shifts the deal by one model from one seed to the next. In a jury every model
therefore holds 12 / k seats, and over a block every juror is played exactly once
by each model. The juror and the model are balanced against each other, so their
effects can be told apart.

Reading (`seat_effects`): for every seat, the vote at which the juror first votes
not guilty (0 = initial vote; a juror who never does counts as one vote after the
last). The spread of that number is split between the juror (the persona), the
model and the rest. Juror 8 is left out: he starts at not guilty by design.

Criteria written down before the runs (December 2026). The one-model result is
said to hold without that model alone if, in the permuted juries,

1. every jury moves towards not guilty and reaches six not-guilty votes;
2. the mean Spearman correlation with the film's switching order is at least 0.7;
3. the juror explains more of the spread than the model does.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from statistics import mean

from pydantic import BaseModel, ConfigDict

from jury_sim.analysis import first_not_guilty_round
from jury_sim.film import FILM_DISSIDENT
from jury_sim.models import RunRecord


def permuted_models(models: Sequence[str], jurors: Sequence[int], seed: int) -> dict[int, str]:
    """Model of each juror for this seed (see the module docstring)."""
    k = len(models)
    if k < 2 or len(set(models)) != k:
        raise ValueError("a permutation needs at least two distinct models")
    block, shift = divmod(seed, k)
    seats = sorted(jurors)
    random.Random(block).shuffle(seats)
    dealt = {juror: models[(i + shift) % k] for i, juror in enumerate(seats)}
    return {juror: dealt[juror] for juror in sorted(dealt)}


class ModelSeats(BaseModel):
    """What the seats held by one model did, Juror 8 excluded."""

    model_config = ConfigDict(frozen=True)

    seats: int
    mean_first_not_guilty_vote: float
    never_not_guilty: int
    failed_turns: int


class SeatEffects(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_runs: int
    by_model: dict[str, ModelSeats]
    # juror -> model -> mean first not-guilty vote
    by_juror: dict[int, dict[str, float]]
    juror_share: float  # share of the spread (sum of squares) explained by the juror
    model_share: float


def seat_effects(records: Sequence[RunRecord]) -> SeatEffects:
    """Split the switching times between juror and model. Needs a balanced set of runs."""
    seats: list[tuple[int, str, int, bool]] = []  # juror, model, first vote, never
    failed: dict[str, int] = {}
    for record in records:
        first = first_not_guilty_round(record)
        never = record.config.deliberation_rounds + 1
        for juror, model in record.config.models.items():
            failed.setdefault(model, 0)
            if juror != FILM_DISSIDENT:
                vote = first[juror]
                seats.append((juror, model, never if vote is None else vote, vote is None))
        for rnd in record.rounds:
            for turn in rnd.turns:
                if turn.status in ("parse_error", "call_error"):
                    failed[record.config.models[turn.juror_id]] += 1

    jurors = sorted({s[0] for s in seats})
    models = sorted(failed)
    cells = {(j, m): [s[2] for s in seats if s[:2] == (j, m)] for j in jurors for m in models}
    if not seats or len({len(c) for c in cells.values()}) != 1:
        raise ValueError("unbalanced: every juror must be played equally often by every model")

    grand = mean(s[2] for s in seats)
    total = sum((s[2] - grand) ** 2 for s in seats)

    def share(index: int, levels: Sequence[object]) -> float:
        groups = [[s[2] for s in seats if s[index] == level] for level in levels]
        between = sum(len(g) * (mean(g) - grand) ** 2 for g in groups)
        return round(between / total, 3) if total else 0.0

    return SeatEffects(
        n_runs=len(records),
        by_model={
            m: ModelSeats(
                seats=sum(s[1] == m for s in seats),
                mean_first_not_guilty_vote=round(mean(s[2] for s in seats if s[1] == m), 2),
                never_not_guilty=sum(s[1] == m and s[3] for s in seats),
                failed_turns=failed[m],
            )
            for m in models
        },
        by_juror={j: {m: round(mean(cells[j, m]), 2) for m in models} for j in jurors},
        juror_share=share(0, jurors),
        model_share=share(1, models),
    )


def seat_effects_markdown(effects: SeatEffects, *, title: str) -> str:
    models = list(effects.by_model)
    short = [m.removeprefix("vertex/") for m in models]
    lines = [
        f"## {title}",
        "",
        "First vote at which a juror votes not guilty (0 = initial vote; never = one vote after "
        "the last).",
        f"{effects.n_runs} runs, Juror 8 excluded.",
        "",
        "| Model | Seats | Mean first not-guilty vote | Never not guilty | Failed turns |",
        "|---|---|---|---|---|",
        *(
            f"| {name} | {s.seats} | {s.mean_first_not_guilty_vote} | {s.never_not_guilty} "
            f"| {s.failed_turns} |"
            for name, s in zip(short, effects.by_model.values(), strict=True)
        ),
        "",
        f"Share of the spread explained by the juror: {effects.juror_share:.1%}; "
        f"by the model: {effects.model_share:.1%}.",
        "",
        f"| Juror | {' | '.join(short)} |",
        f"|---|{'---|' * len(models)}",
        *(
            f"| {juror} | {' | '.join(str(row[m]) for m in models)} |"
            for juror, row in effects.by_juror.items()
        ),
    ]
    return "\n".join(lines)
