"""The replay page must show the published runs: same votes, same totals."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"

_spec = importlib.util.spec_from_file_location(
    "build_site_data", ROOT / "scripts" / "build_site_data.py"
)
build_site_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_site_data)


def test_site_data_is_current():
    """If this fails, run `make site-data` and commit site/data/."""
    expected = build_site_data.build()
    assert {p.name for p in DATA.glob("*.json")} == set(expected)
    for name, content in expected.items():
        assert (DATA / name).read_text(encoding="utf-8") == content, name


def test_site_index_matches_published_results():
    published = json.loads((ROOT / "results" / "llm-gemini35flash-12r.json").read_text())
    index = json.loads((DATA / "index.json").read_text())
    assert index["film"] == published["film"]["not_guilty_trajectory"]
    assert len(index["juries"]) == len(published["runs"]) == 10
    for shown, run in zip(index["juries"], published["runs"], strict=True):
        assert shown["run"] == run["run_id"]
        assert shown["verdict"] == run["verdict"] == "hung"
        assert " ".join(map(str, shown["notGuilty"])) == run["not_guilty_trajectory"]
        assert shown["dtw"] == run["dtw_to_film"]
