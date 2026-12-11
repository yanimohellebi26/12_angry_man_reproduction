"""Non-regression: the figures published in results/ must be regenerable bit for bit.

If a change to the baseline or to the metrics moves these numbers, regenerate them
with `make baseline`, copy the summaries to results/ and update the README.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jury_sim.cli import main

RESULTS = Path(__file__).resolve().parents[1] / "results"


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
