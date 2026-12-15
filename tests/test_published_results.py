"""Non-regression: the figures published in results/ must be regenerable bit for bit.

If a change to the baseline or to the metrics moves these numbers, regenerate them
with `make baseline` (and `make llm-analyze` for the LLM runs, which calls no
model), copy the summaries to results/ and update the README.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from jury_sim.cli import main
from jury_sim.simulation import replay
from jury_sim.storage import load_run

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LLM_RUNS = sorted((ROOT / "runs" / "llm-gemini35flash-12r").glob("run_*.json"))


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


def test_recorded_llm_runs_replay_identically():
    assert len(LLM_RUNS) == 10
    for path in LLM_RUNS:
        record = load_run(path)
        assert record.config.backend == "llm"
        assert asyncio.run(replay(record)).model_dump() == record.model_dump(), path.name


def test_llm_summary_matches_recorded_runs(tmp_path, capsys):
    published = json.loads((RESULTS / "llm-gemini35flash-12r.json").read_text())
    code = main(["analyze", *map(str, LLM_RUNS), "--out", str(tmp_path / "summary"),
                 "--title", "x"])
    capsys.readouterr()
    assert code == 0
    regenerated = json.loads((tmp_path / "summary.json").read_text())
    assert regenerated["aggregate"] == published["aggregate"]
    assert regenerated["runs"] == published["runs"]
