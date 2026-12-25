"""Models permuted between the seats: balance of the design, juror/model split."""

from __future__ import annotations

from collections import Counter

import pytest

from jury_sim.models import JurorResponse, RoundRecord, RunConfig, RunRecord, Turn, Vote
from jury_sim.permutation import permuted_models, seat_effects
from jury_sim.storage import load_mapping

MODELS = ("vertex/a", "vertex/b", "vertex/c")
JURORS = tuple(range(1, 13))


def _run(seed: int, first_vote, rounds: int = 4) -> RunRecord:
    """A run where juror j, played by model m, votes not guilty from vote first_vote(j, m) on."""
    models = permuted_models(MODELS, JURORS, seed)
    votes = tuple(
        RoundRecord(round_num=r, turns=tuple(
            Turn(juror_id=j, response=JurorResponse(
                statement="x", conviction=5,
                vote=Vote.NOT_GUILTY if r >= first_vote(j, m) else Vote.GUILTY))
            for j, m in models.items()))
        for r in range(rounds + 1)
    )
    config = RunConfig(backend="llm", deliberation_rounds=rounds, models=models)
    return RunRecord(run_id=str(seed), created_at="", config=config, rounds=votes)


def test_every_jury_is_shared_equally_and_every_block_covers_each_juror_and_model():
    for block in range(3):
        juries = [permuted_models(MODELS, JURORS, 3 * block + s) for s in range(3)]
        for jury in juries:
            assert set(Counter(jury.values()).values()) == {4}
        for juror in JURORS:
            assert {jury[juror] for jury in juries} == set(MODELS)
    assert permuted_models(MODELS, JURORS, 0) != permuted_models(MODELS, JURORS, 3)
    assert permuted_models(MODELS, JURORS, 5) == permuted_models(MODELS, JURORS, 5)


def test_permutation_needs_several_models():
    with pytest.raises(ValueError):
        permuted_models(["vertex/a"], JURORS, 0)


def test_given_models_reach_the_specs():
    models = permuted_models(MODELS, JURORS, 1)
    specs = load_mapping(list(JURORS), models=models, reasoning_effort="minimal")
    assert {j: s.model for j, s in specs.items()} == models


def test_split_is_all_juror_when_only_the_juror_matters():
    effects = seat_effects([_run(s, lambda j, m: j % 4) for s in range(3)])
    assert (effects.juror_share, effects.model_share) == (1.0, 0.0)


def test_split_is_all_model_when_only_the_model_matters():
    # Model c never votes not guilty: counted as vote 5, one after the last.
    order = {"vertex/a": 1, "vertex/b": 3, "vertex/c": 99}
    effects = seat_effects([_run(s, lambda j, m: order[m]) for s in range(6)])
    assert (effects.juror_share, effects.model_share) == (0.0, 1.0)
    assert effects.by_model["vertex/c"].never_not_guilty == 22
    assert effects.by_model["vertex/c"].mean_first_not_guilty_vote == 5
    assert 8 not in effects.by_juror


def test_unbalanced_runs_are_refused():
    with pytest.raises(ValueError, match="unbalanced"):
        seat_effects([_run(s, lambda j, m: 1) for s in range(2)])
