"""Robust extraction of a JSON object from messy LLM output.

Ported from `12_angry_man_geopol/src/orchestrator/json_extract.py`. Small and
reasoning models break JSON in predictable ways:

- `<think>...</think>` reasoning blocks (Qwen3, DeepSeek-R1…);
- Markdown fences around the object;
- prose before or after the object.
"""

from __future__ import annotations

import json
import re

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json_object(raw: str) -> dict:
    """Return the first JSON object in `raw`, ignoring think tags, fences and prose.

    Raises ValueError when there is no parsable object.
    """
    if not raw or not raw.strip():
        raise ValueError("empty model response")

    text = _THINK_RE.sub("", raw)
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object found in response")

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("parsed JSON is not an object")
    return data
