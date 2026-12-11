"""Generic multi-agent plumbing, ported from the sibling project `12_angry_man_geopol`.

- `router`: LiteLLM router with retries, exponential backoff, a fallback model,
  a per-provider concurrency cap and cost accounting.
- `json_extract`: tolerant extraction of a JSON object from messy LLM output.

Nothing in this package knows about juries, so it can be shared back.
"""
