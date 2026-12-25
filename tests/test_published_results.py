"""Non-regression: the figures published in results/ must be regenerable bit for bit.

If a change to the baseline or to the metrics moves these numbers, regenerate them
with `make baseline` (and `make llm-analyze permuted-analyze` for the LLM runs,
which calls no model), copy the summaries to results/ and update the README.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from jury_sim.cli import main
from jury_sim.permutation import permuted_models
from jury_sim.simulation import replay
from jury_sim.storage import load_run

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LLM_BATCHES = {"llm-gemini35flash-12r": 10, "llm-permuted-12r": 9}


def _runs(batch: str) -> list[Path]:
    return sorted((ROOT / "runs" / batch).glob("run_*.json"))


@pytest.mark.parametrize("rounds", [3, 12])
def test_baseline_matches_published_summary(rounds, tmp_path, capsys):
    published = json.loads((RESULTS / f"heuristic-{rounds}r.json").read_text())
    code = main([
        "batch", "--backend", "heuristic", "--runs", "200", "--rounds", str(rounds),
        "--out-dir", str(tmp_path), "--quiet", "--title", "x",
    ])
    capsys.readouterr()
    assert code == 0
    regenerated = json.loads((tmp_path / "summary.json").read_text())
    assert regenerated["aggregate"] == published["aggregate"]
    assert regenerated["runs"] == published["runs"]


@pytest.mark.parametrize("batch", LLM_BATCHES)
def test_recorded_llm_runs_replay_identically(batch):
    paths = _runs(batch)
    assert len(paths) == LLM_BATCHES[batch]
    for path in paths:
        record = load_run(path)
        assert record.config.backend == "llm"
        assert asyncio.run(replay(record)).model_dump() == record.model_dump(), path.name


@pytest.mark.parametrize("batch", LLM_BATCHES)
def test_llm_summary_matches_recorded_runs(batch, tmp_path, capsys):
    published = json.loads((RESULTS / f"{batch}.json").read_text())
    code = main(["analyze", *map(str, _runs(batch)), "--out", str(tmp_path / "summary"),
                 "--title", "x"])
    capsys.readouterr()
    assert code == 0
    regenerated = json.loads((tmp_path / "summary.json").read_text())
    assert regenerated["aggregate"] == published["aggregate"]
    assert regenerated["runs"] == published["runs"]


def test_permuted_runs_follow_the_design_and_match_the_published_split(tmp_path, capsys):
    records = [load_run(p) for p in _runs("llm-permuted-12r")]
    # The order the Makefile passes them in: it decides which model a seed deals first.
    models = ["vertex/gemini-3.5-flash", "vertex/gemini-3.5-flash-lite",
              "vertex/gemini-3.1-flash-lite"]
    for record in records:
        expected = permuted_models(models, record.config.jurors, record.config.seed)
        assert record.config.models == expected
        assert all(t.model == expected[t.juror_id] for r in record.rounds for t in r.turns)
    code = main(["by-model", *map(str, _runs("llm-permuted-12r")), "--out", str(tmp_path / "s")])
    capsys.readouterr()
    assert code == 0
    published = json.loads((RESULTS / "llm-permuted-12r-by-model.json").read_text())
    assert json.loads((tmp_path / "s.json").read_text()) == published
