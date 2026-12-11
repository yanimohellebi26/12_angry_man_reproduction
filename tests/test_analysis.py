"""Opinion-dynamics metrics, checked against cases with a known answer."""

from __future__ import annotations

import asyncio

import pytest

from fakes import ScriptedBackend, answer
from jury_sim.analysis import (
    aggregate,
    analyse_run,
    convergence_index,
    dtw_distance,
    film_reference,
    switches_per_round,
    tipping_round,
)
from jury_sim.film import FILM_NOT_GUILTY_TRAJECTORY, FILM_SWITCH_PHASE, film_flips
from jury_sim.models import RunConfig, Verdict
from jury_sim.simulation import JuryOrchestrator


def scripted_run(vote_of, rounds: int):
    backend = ScriptedBackend(lambda juror, rnd, attempt: answer(vote_of(juror, rnd)))
    config = RunConfig(backend="scripted", deliberation_rounds=rounds)
    return asyncio.run(JuryOrchestrator(backend, config, run_id="s").run())


def film_vote(juror: int, rnd: int) -> str:
    return "not_guilty" if FILM_SWITCH_PHASE[juror] <= rnd else "guilty"


def test_ground_truth_is_internally_consistent():
    # The switching phases must add up to the film's vote counts.
    for vote_index, not_guilty in enumerate(FILM_NOT_GUILTY_TRAJECTORY):
        assert sum(p <= vote_index for p in FILM_SWITCH_PHASE.values()) == not_guilty
    assert film_flips() == [1, 2, 2, 3, 2, 1]


def test_a_run_that_replays_the_film_scores_perfectly():
    record = scripted_run(film_vote, rounds=6)
    result = analyse_run(record)
    assert result.not_guilty_trajectory == list(FILM_NOT_GUILTY_TRAJECTORY)
    assert result.dtw_to_film == 0.0
    assert result.switch_order_spearman == pytest.approx(1.0)
    assert result.tipping_round == 3
    assert result.verdict is Verdict.NOT_GUILTY
    assert result.dissident_holdout_rounds == film_reference()["dissident_holdout_votes"] == 3
    assert [s["to_not_guilty"] for s in result.switches] == film_flips()
    assert result.total_switches_to_guilty == 0


def test_reversed_order_gives_negative_spearman():
    # Juror 3 (last in the film) switches first, Juror 9 (first in the film) last.
    reverse = {j: 6 - p for j, p in FILM_SWITCH_PHASE.items()}
    reverse[8] = 0  # keep the dissident as the initial not-guilty vote
    record = scripted_run(lambda j, r: "not_guilty" if reverse[j] <= r else "guilty", rounds=6)
    assert analyse_run(record).switch_order_spearman < -0.3


def test_switches_count_both_directions():
    # Juror 12 flips to not guilty in round 1, then back to guilty in round 2.
    def vote(juror: int, rnd: int) -> str:
        if juror == 8 or (juror == 12 and rnd == 1):
            return "not_guilty"
        return "guilty"

    record = scripted_run(vote, rounds=2)
    assert switches_per_round(record) == [
        {"round": 1, "to_not_guilty": 1, "to_guilty": 0},
        {"round": 2, "to_not_guilty": 0, "to_guilty": 1},
    ]


def test_no_switch_means_undefined_order_and_hung_jury():
    record = scripted_run(lambda j, r: "not_guilty" if j == 8 else "guilty", rounds=3)
    result = analyse_run(record)
    assert result.switch_order_spearman is None
    assert result.verdict is Verdict.HUNG
    assert result.dtw_to_film == dtw_distance(FILM_NOT_GUILTY_TRAJECTORY, [1, 1, 1, 1])


def test_dtw_basic_properties():
    assert dtw_distance([1, 2, 3], [1, 2, 3]) == 0.0
    assert dtw_distance([1, 2, 3], [1, 1, 2, 2, 3]) == 0.0  # same shape, slower
    assert dtw_distance([0, 0], [1, 1]) == dtw_distance([1, 1], [0, 0]) == 2.0
    with pytest.raises(ValueError):
        dtw_distance([], [1])


def test_tipping_round_and_convergence_index():
    assert tipping_round([1, 2, 4, 6, 9]) == 3
    assert tipping_round([1, 1, 2]) is None
    assert convergence_index([1, 10, 1, 10], [5, 5, 5, 5]) == 1.0
    assert convergence_index([3, 3], [1, 9]) == 0.0


def test_aggregate_pads_runs_that_stopped_early():
    film_run = analyse_run(scripted_run(film_vote, rounds=6))
    stuck = analyse_run(scripted_run(lambda j, r: "not_guilty" if j == 8 else "guilty", rounds=6))
    agg = aggregate([film_run, stuck])
    assert agg.n_runs == 2
    assert agg.verdicts == {"guilty": 0, "not_guilty": 1, "hung": 1}
    assert agg.mean_not_guilty_trajectory == [1.0, 1.5, 2.5, 3.5, 5.0, 6.0, 6.5]
    assert agg.spearman_defined_runs == 1
