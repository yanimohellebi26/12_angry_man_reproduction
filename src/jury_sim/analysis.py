"""Opinion dynamics of a run and its distance to the film.

Per run:

- the not-guilty trajectory (votes after each round) and the vote switches per
  round, in both directions;
- the DTW distance between that trajectory and the film's seven formal votes
  (spec §5.1: DTW, because the same switches may happen at different rounds);
- the Spearman correlation between the order in which jurors switch to not
  guilty in the run and in the film (spec §5.3);
- the tipping round (first round with at least 6 not-guilty votes), how long
  Juror 8 holds out in the minority, and which pivotal arguments appear.

`influence_graph` and `convergence_index` are ported from the analytics engine of
`12_angry_man_geopol` (`src/analytics/influence.py`, `metrics.py`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from statistics import mean, pstdev

import networkx as nx
import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import spearmanr

from jury_sim.film import (
    FILM_DISSIDENT,
    FILM_NOT_GUILTY_TRAJECTORY,
    FILM_SWITCH_PHASE,
    PIVOT_ARGUMENTS,
    TIPPING_THRESHOLD,
)
from jury_sim.models import RunRecord, Verdict, Vote

# ----------------------------------------------------------------- primitives


def dtw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Classic dynamic time warping with |x - y| cost. 0 iff the series match after warping."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("DTW needs two non-empty series")
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(float(a[i - 1]) - float(b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])


def convergence_index(v0: Sequence[float], vt: Sequence[float]) -> float:
    """IC = 1 - Var(V(t)) / Var(V(0)); 0 = no convergence, 1 = consensus (from geopol)."""
    var0 = float(np.var(v0))
    if var0 == 0.0:
        return 0.0
    return 1.0 - float(np.var(vt)) / var0


def tipping_round(trajectory: Sequence[int], threshold: int = TIPPING_THRESHOLD) -> int | None:
    """First round index where not-guilty votes reach `threshold`, or None."""
    return next((i for i, ng in enumerate(trajectory) if ng >= threshold), None)


# -------------------------------------------------------------------- per run


def switches_per_round(record: RunRecord) -> list[dict[str, int]]:
    """Vote switches in each deliberation round, in both directions."""
    out: list[dict[str, int]] = []
    for rnd in record.rounds[1:]:
        to_ng = sum(t.changed_vote and t.response.vote is Vote.NOT_GUILTY for t in rnd.turns)
        to_g = sum(t.changed_vote and t.response.vote is Vote.GUILTY for t in rnd.turns)
        out.append({"round": rnd.round_num, "to_not_guilty": to_ng, "to_guilty": to_g})
    return out


def first_not_guilty_round(record: RunRecord) -> dict[int, int | None]:
    """For each juror, the first round in which they vote not guilty (None = never)."""
    first: dict[int, int | None] = dict.fromkeys(record.config.jurors)
    for rnd in record.rounds:
        for juror, vote in rnd.votes().items():
            if vote is Vote.NOT_GUILTY and first.get(juror) is None:
                first[juror] = rnd.round_num
    return first


def switch_order_spearman(record: RunRecord) -> float | None:
    """Spearman correlation between the run's and the film's switching order.

    Jurors who never vote not guilty get rank "after the last round" (a tie).
    Returns None when nobody switched during the deliberation: the order is then
    undefined, and a correlation would only reflect who voted not guilty at first.
    """
    first = first_not_guilty_round(record)
    jurors = [j for j in sorted(first) if j in FILM_SWITCH_PHASE]
    if not any((first[j] or 0) > 0 for j in jurors):
        return None
    last = len(record.rounds)
    sim = [first[j] if first[j] is not None else last for j in jurors]
    film = [FILM_SWITCH_PHASE[j] for j in jurors]
    if len(set(sim)) < 2 or len(set(film)) < 2:
        return None
    rho = spearmanr(film, sim).statistic
    return None if math.isnan(rho) else float(rho)


def dissident_holdout(record: RunRecord, juror: int = FILM_DISSIDENT) -> int | None:
    """Rounds in which the dissident votes not guilty while not guilty is the minority."""
    if juror not in record.config.jurors:
        return None
    held = 0
    for rnd in record.rounds:
        tally = rnd.tally()
        if rnd.votes().get(juror) is Vote.NOT_GUILTY and tally.not_guilty < tally.guilty:
            held += 1
    return held


def argument_discovery(record: RunRecord) -> dict[str, int | None]:
    """First round in which each pivotal argument of the film is put forward.

    Lexical detection on statements and argument labels of jurors voting not
    guilty; approximate by design (an LLM judge is planned in PLAN.md §6).
    """
    found: dict[str, int | None] = dict.fromkeys(a.key for a in PIVOT_ARGUMENTS)
    for rnd in record.rounds:
        for turn in rnd.turns:
            if turn.response.vote is not Vote.NOT_GUILTY:
                continue
            text = " ".join((turn.response.statement, *turn.response.arguments)).lower()
            for arg in PIVOT_ARGUMENTS:
                if found[arg.key] is None and (
                    arg.key in turn.response.arguments or any(k in text for k in arg.keywords)
                ):
                    found[arg.key] = rnd.round_num
    return found


def influence_graph(record: RunRecord) -> nx.DiGraph:
    """Directed graph i -> j weighted by how often juror i answered juror j (from geopol)."""
    graph: nx.DiGraph = nx.DiGraph()
    graph.add_nodes_from(record.config.jurors)
    for rnd in record.rounds:
        for turn in rnd.turns:
            for target in turn.response.addressed_to:
                if target == turn.juror_id or target not in graph:
                    continue
                if graph.has_edge(turn.juror_id, target):
                    graph[turn.juror_id][target]["weight"] += 1
                else:
                    graph.add_edge(turn.juror_id, target, weight=1)
    return graph


def most_addressed(record: RunRecord) -> int | None:
    """Juror with the highest PageRank in the influence graph (None if no edges)."""
    graph = influence_graph(record)
    if graph.number_of_edges() == 0:
        return None
    rank = nx.pagerank(graph, weight="weight")
    return max(rank, key=lambda j: (rank[j], -j))


class RunAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    backend: str
    n_jurors: int
    rounds_played: int
    verdict: Verdict
    not_guilty_trajectory: list[int]
    switches: list[dict[str, int]]
    total_switches_to_not_guilty: int
    total_switches_to_guilty: int
    dtw_to_film: float
    switch_order_spearman: float | None
    tipping_round: int | None
    dissident_holdout_rounds: int | None
    conviction_convergence: float
    arguments_found: dict[str, int | None]
    most_addressed_juror: int | None
    failed_turn_rate: float


def analyse_run(record: RunRecord) -> RunAnalysis:
    trajectory = record.not_guilty_trajectory()
    switches = switches_per_round(record)
    turns = [t for r in record.rounds for t in r.turns]
    failed = sum(t.status in ("parse_error", "call_error") for t in turns)

    def signed_conviction(rnd_index: int) -> list[float]:
        rnd = record.rounds[rnd_index]
        return [
            t.response.conviction * (1 if t.response.vote is Vote.GUILTY else -1)
            for t in sorted(rnd.turns, key=lambda t: t.juror_id)
        ]

    return RunAnalysis(
        run_id=record.run_id,
        backend=record.config.backend,
        n_jurors=len(record.config.jurors),
        rounds_played=max(0, len(record.rounds) - 1),
        verdict=record.verdict or Verdict.HUNG,
        not_guilty_trajectory=trajectory,
        switches=switches,
        total_switches_to_not_guilty=sum(s["to_not_guilty"] for s in switches),
        total_switches_to_guilty=sum(s["to_guilty"] for s in switches),
        dtw_to_film=dtw_distance(FILM_NOT_GUILTY_TRAJECTORY, trajectory),
        switch_order_spearman=switch_order_spearman(record),
        tipping_round=tipping_round(trajectory),
        dissident_holdout_rounds=dissident_holdout(record),
        conviction_convergence=convergence_index(signed_conviction(0), signed_conviction(-1)),
        arguments_found=argument_discovery(record),
        most_addressed_juror=most_addressed(record),
        failed_turn_rate=failed / len(turns) if turns else 0.0,
    )


# ------------------------------------------------------------------ aggregate


class Aggregate(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_runs: int
    backends: list[str]
    verdicts: dict[str, int]
    mean_not_guilty_trajectory: list[float]
    mean_switches_to_not_guilty_per_round: list[float]
    mean_switches_to_guilty_per_round: list[float]
    dtw_mean: float
    dtw_std: float
    spearman_mean: float | None
    spearman_defined_runs: int
    tipping_rate: float
    dissident_holdout_mean: float | None
    argument_discovery_rate: dict[str, float]
    failed_turn_rate: float


def _column_means(rows: Iterable[Sequence[float]]) -> list[float]:
    """Column means; a run that stopped early on unanimity keeps its final value."""
    table = [list(r) for r in rows if len(r)]
    width = max((len(r) for r in table), default=0)
    return [
        round(mean(r[i] if i < len(r) else r[-1] for r in table), 3) for i in range(width)
    ]


def aggregate(analyses: Sequence[RunAnalysis]) -> Aggregate:
    if not analyses:
        raise ValueError("nothing to aggregate")
    dtws = [a.dtw_to_film for a in analyses]
    rhos = [a.switch_order_spearman for a in analyses if a.switch_order_spearman is not None]
    holdouts = [a.dissident_holdout_rounds for a in analyses if a.dissident_holdout_rounds is not None]
    verdicts = {v.value: sum(a.verdict is v for a in analyses) for v in Verdict}
    n = len(analyses)

    # Rounds not played (the run stopped early on unanimity) count as zero switches.
    width = max(len(a.switches) for a in analyses)

    def padded(a: RunAnalysis, key: str) -> list[int]:
        return [s[key] for s in a.switches] + [0] * (width - len(a.switches))

    to_ng = [padded(a, "to_not_guilty") for a in analyses]
    to_g = [padded(a, "to_guilty") for a in analyses]
    return Aggregate(
        n_runs=n,
        backends=sorted({a.backend for a in analyses}),
        verdicts=verdicts,
        mean_not_guilty_trajectory=_column_means(a.not_guilty_trajectory for a in analyses),
        mean_switches_to_not_guilty_per_round=_column_means(to_ng) if width else [],
        mean_switches_to_guilty_per_round=_column_means(to_g) if width else [],
        dtw_mean=round(mean(dtws), 3),
        dtw_std=round(pstdev(dtws), 3),
        spearman_mean=round(mean(rhos), 3) if rhos else None,
        spearman_defined_runs=len(rhos),
        tipping_rate=round(sum(a.tipping_round is not None for a in analyses) / n, 3),
        dissident_holdout_mean=round(mean(holdouts), 3) if holdouts else None,
        argument_discovery_rate={
            arg.key: round(sum(a.arguments_found[arg.key] is not None for a in analyses) / n, 3)
            for arg in PIVOT_ARGUMENTS
        },
        failed_turn_rate=round(mean(a.failed_turn_rate for a in analyses), 4),
    )


def film_reference() -> dict[str, object]:
    """The film's own figures, in the same vocabulary as `Aggregate`."""
    t = FILM_NOT_GUILTY_TRAJECTORY
    return {
        "not_guilty_trajectory": list(t),
        "switches_to_not_guilty_per_vote": [t[i] - t[i - 1] for i in range(1, len(t))],
        "switches_to_guilty": 0,
        "tipping_vote": tipping_round(t),
        "verdict": "not_guilty",
        "dissident_holdout_votes": sum(1 for ng in t if ng < 12 - ng),
    }


def aggregate_markdown(agg: Aggregate, *, title: str) -> str:
    film = film_reference()
    lines = [
        f"## {title}",
        "",
        f"- Runs: {agg.n_runs} (backend: {', '.join(agg.backends)})",
        f"- Verdicts: {agg.verdicts['not_guilty']} not guilty, {agg.verdicts['guilty']} guilty, "
        f"{agg.verdicts['hung']} hung",
        f"- Mean not-guilty votes per round: {agg.mean_not_guilty_trajectory} "
        f"(film, per formal vote: {film['not_guilty_trajectory']})",
        f"- Mean switches to not guilty per round: {agg.mean_switches_to_not_guilty_per_round} "
        f"(film: {film['switches_to_not_guilty_per_vote']})",
        f"- Mean switches back to guilty per round: {agg.mean_switches_to_guilty_per_round} "
        "(film: none)",
        f"- DTW distance to the film trajectory: {agg.dtw_mean} ± {agg.dtw_std} "
        "(0 = same trajectory)",
        f"- Spearman, switching order vs film: {agg.spearman_mean} "
        f"(defined in {agg.spearman_defined_runs}/{agg.n_runs} runs)",
        f"- Runs reaching 6 not-guilty votes: {agg.tipping_rate:.0%}",
        f"- Rounds Juror 8 holds out in the minority: {agg.dissident_holdout_mean} "
        f"(film: {film['dissident_holdout_votes']} formal votes)",
        "- Pivotal arguments found (share of runs): "
        + ", ".join(f"{k} {v:.0%}" for k, v in agg.argument_discovery_rate.items()),
        f"- Failed turns: {agg.failed_turn_rate:.1%}",
    ]
    return "\n".join(lines)
