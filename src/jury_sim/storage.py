"""Reading and writing runs, model mappings and the optional `.env` file."""

from __future__ import annotations

import json
import os
from pathlib import Path

from jury_sim.core.router import ModelSpec
from jury_sim.models import RunRecord


def save_run(record: RunRecord, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_run(path: Path) -> RunRecord:
    return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))


def load_env_file(path: Path | None = None) -> list[str]:
    """Export KEY=VALUE lines of a `.env` file without overriding the environment.

    Returns the names that were set (never the values). LiteLLM reads provider
    keys such as OPENAI_API_KEY straight from the environment.
    """
    path = path or Path(".env")
    if not path.is_file():
        return []
    exported = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
            exported.append(key)
    return exported


def load_mapping(
    juror_ids: list[int],
    *,
    mapping_file: Path | None = None,
    model: str | None = None,
    fallback_model: str | None = None,
    api_base: str | None = None,
    json_mode: bool = True,
    reasoning_effort: str | None = None,
    models: dict[int, str] | None = None,
) -> dict[int, ModelSpec]:
    """Model of each juror: one for all (`model`), a JSON mapping file, or given (`models`).

    Mapping file format::

        {"default": "ollama/qwen2.5:7b-instruct", "fallback": null,
         "api_base": null, "json_mode": true, "reasoning_effort": null,
         "jurors": {"8": "openai/gpt-4o-mini"}}
    """
    data: dict = {}
    if mapping_file is not None:
        data = json.loads(mapping_file.read_text(encoding="utf-8"))
    default = model or data.get("default")
    per_juror = {int(k): v for k, v in data.get("jurors", {}).items()}
    per_juror |= models or {}
    fallback = fallback_model or data.get("fallback")
    base = api_base or data.get("api_base")
    use_json = json_mode and bool(data.get("json_mode", True))
    effort = reasoning_effort or data.get("reasoning_effort")
    specs: dict[int, ModelSpec] = {}
    for jid in juror_ids:
        chosen = per_juror.get(jid, default)
        if not chosen:
            raise ValueError(f"no model for juror {jid}: pass --model or a mapping file")
        specs[jid] = ModelSpec(
            model=chosen,
            fallback_model=fallback,
            api_base=base,
            json_mode=use_json,
            reasoning_effort=effort,
        )
    return specs
