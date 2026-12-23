"""Write site/data/ from the recorded LLM runs: what the replay page reads.

`index.json` holds the film's votes and, for each jury, its published figures.
`jury-<n>.json` holds the 13 votes of one jury: what each juror said, voted and
answered to. Nothing is computed by a model; the files are derived from
runs/llm-gemini35flash-12r/ and tests/test_site_data.py checks they are current.

    python scripts/build_site_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

from jury_sim.analysis import analyse_run
from jury_sim.film import FILM_NOT_GUILTY_TRAJECTORY
from jury_sim.models import RunRecord, Turn, Vote
from jury_sim.storage import load_run

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "llm-gemini35flash-12r"
OUT = ROOT / "site" / "data"


def _turn(turn: Turn) -> dict[str, object]:
    r = turn.response
    # Argument labels are free text from the model ("the_knife", "The knife").
    labels = [a.replace("_", " ").strip() for a in r.arguments]
    return {
        "notGuilty": r.vote is Vote.NOT_GUILTY,
        "conviction": r.conviction,
        "to": [j for j in r.addressed_to if j != turn.juror_id],
        "arguments": list({label.lower(): label for label in labels if label}.values()),
        "statement": r.statement,
    }


def _jury(record: RunRecord) -> dict[str, object]:
    return {
        "run": record.run_id,
        "votes": [
            [_turn(t) for t in sorted(rnd.turns, key=lambda t: t.juror_id)]
            for rnd in record.rounds
        ],
    }


def build() -> dict[str, str]:
    """File name -> content, for every file of site/data/."""
    records = [load_run(p) for p in sorted(RUNS.glob("run_*.json"))]
    juries = []
    for record in records:
        a = analyse_run(record)
        juries.append({
            "run": a.run_id,
            "verdict": a.verdict.value,
            "notGuilty": a.not_guilty_trajectory,
            "dtw": a.dtw_to_film,
            "spearman": round(a.switch_order_spearman or 0, 2),
        })
    files = {"index.json": {"film": list(FILM_NOT_GUILTY_TRAJECTORY), "juries": juries}}
    files |= {f"jury-{i}.json": _jury(r) for i, r in enumerate(records, start=1)}
    return {
        name: json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
        for name, data in files.items()
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in build().items():
        (OUT / name).write_text(content, encoding="utf-8")
        print(f"{name}: {len(content.encode()) / 1024:.0f} kB")
