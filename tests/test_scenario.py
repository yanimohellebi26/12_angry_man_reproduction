"""End-to-end minimal scenario: 12 jurors, initial vote, 3 deliberation rounds, verdict,
replayable JSON output."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fakes import ScriptedBackend, answer
from jury_sim.backends import HeuristicBackend
from jury_sim.cli import main
from jury_sim.jurors import select_profiles
from jury_sim.models import RunConfig, Verdict, Vote
from jury_sim.simulation import JuryOrchestrator, decide_verdict, replay
from jury_sim.storage import load_run, save_run

EXAMPLE = Path(__file__).resolve().parents[1] / "runs" / "examples" / "heuristic_seed0.json"
ALL_JURORS = tuple(range(1, 13))


def heuristic_run(
    seed: int, rounds: int = 3, *, stop: bool = True, jurors: tuple[int, ...] = ALL_JURORS
):
    config = RunConfig(
        backend="heuristic",
        deliberation_rounds=rounds,
        stop_on_unanimity=stop,
        jurors=jurors,
        seed=seed,
    )
    backend = HeuristicBackend(select_profiles(jurors), seed=seed)
    return asyncio.run(
        JuryOrchestrator(backend, config, run_id=f"t{seed}", created_at="2026-01-01").run()
    )


def test_minimal_scenario_has_initial_vote_three_rounds_and_a_verdict():
    record = heuristic_run(seed=0)
    assert [r.round_num for r in record.rounds] == [0, 1, 2, 3]
    assert all(len(r.turns) == 12 for r in record.rounds)
    assert record.rounds[0].tally().model_dump() == {"guilty": 11, "not_guilty": 1}
    assert record.verdict is decide_verdict(record.rounds)
    assert all(t.status == "ok" for r in record.rounds for t in r.turns)


def test_json_output_round_trips_and_replays_identically(tmp_path):
    record = heuristic_run(seed=3)
    path = save_run(record, tmp_path / "run.json")
    loaded = load_run(path)
    assert loaded == record
    assert asyncio.run(replay(loaded)).model_dump() == record.model_dump()


def test_same_seed_same_run_different_seed_different_run():
    a, b = heuristic_run(seed=7), heuristic_run(seed=7)
    assert a.model_dump() == b.model_dump()
    trajectories = {tuple(heuristic_run(seed=s).not_guilty_trajectory()) for s in range(20)}
    assert len(trajectories) > 1


def test_unanimity_stops_the_deliberation():
    backend = ScriptedBackend(lambda juror, rnd, attempt: answer("guilty"))
    config = RunConfig(backend="scripted", deliberation_rounds=3)
    record = asyncio.run(JuryOrchestrator(backend, config).run())
    assert len(record.rounds) == 1
    assert record.verdict is Verdict.GUILTY


def test_ablation_without_juror_8_seats_eleven_jurors():
    record = heuristic_run(seed=0, jurors=tuple(j for j in range(1, 13) if j != 8))
    assert all(len(r.turns) == 11 for r in record.rounds)
    # Without the dissident, everybody opens on guilty: unanimous at once.
    assert record.verdict is Verdict.GUILTY
    assert record.rounds[0].unanimous_vote() is Vote.GUILTY


def test_committed_example_still_replays():
    """Non-regression: the example shipped in runs/examples must replay identically."""
    record = load_run(EXAMPLE)
    assert asyncio.run(replay(record)).model_dump() == record.model_dump()
    assert len(record.rounds) == 4


def test_cli_run_then_replay(tmp_path, capsys):
    out = tmp_path / "cli.json"
    assert main(["run", "--backend", "heuristic", "--seed", "2", "--out", str(out)]) == 0
    assert main(["replay", str(out)]) == 0
    assert "replay identical" in capsys.readouterr().out
