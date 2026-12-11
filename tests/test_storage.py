"""`.env` loading and juror -> model mapping."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from jury_sim.storage import load_env_file, load_mapping

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def test_env_file_sets_missing_keys_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nOPENAI_API_KEY='sk-test'\nexport GROQ_API_KEY=gq\nEMPTY_KEY=\nMISTRAL_API_KEY=new\n"
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EMPTY_KEY", raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "already-set")

    exported = load_env_file(env)

    assert sorted(exported) == ["GROQ_API_KEY", "OPENAI_API_KEY"]
    assert os.environ["OPENAI_API_KEY"] == "sk-test"
    assert os.environ["MISTRAL_API_KEY"] == "already-set"  # never overridden
    assert "EMPTY_KEY" not in os.environ


def test_env_example_lists_provider_keys_without_values():
    lines = [line for line in ENV_EXAMPLE.read_text().splitlines() if "=" in line and not line.startswith("#")]
    keys = {line.split("=", 1)[0]: line.split("=", 1)[1] for line in lines}
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY"):
        assert keys[key] == ""


def test_mapping_file_overrides_default_model(tmp_path):
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({
        "default": "ollama_chat/qwen2.5:7b-instruct",
        "fallback": "groq/llama-3.1-8b-instant",
        "jurors": {"8": "openai/gpt-4o-mini"},
    }))
    specs = load_mapping([1, 8], mapping_file=mapping)
    assert specs[1].model == "ollama_chat/qwen2.5:7b-instruct"
    assert specs[1].provider == "ollama_chat"
    assert specs[8].model == "openai/gpt-4o-mini"
    assert specs[8].fallback_model == "groq/llama-3.1-8b-instant"


def test_mapping_requires_a_model_for_every_juror():
    with pytest.raises(ValueError, match="no model for juror 1"):
        load_mapping([1, 2])
