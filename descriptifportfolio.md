# 12 Angry Men — Computational Reproduction

## Tagline
Reproducing the jury dynamics of the 1957 film "12 Angry Men" with 12 LLM agents mapped to juror personalities.

## Description
A multi-agent simulation of the jury deliberation in "12 Angry Men". Twelve jurors, each played by an LLM with a persona, vote, deliberate in rounds and reach a verdict or a hung jury. Their vote dynamics are compared with the film's seven formal votes (DTW distance, Spearman correlation of the switching order, tipping point, the dissident's holdout, pivotal arguments found). Every run is saved with its raw model outputs and can be replayed identically without calling a model.

No LLM jury has been run yet: the only results so far come from an offline heuristic baseline (no LLM) used to check the pipeline and the metrics. See the README.

## Motivation
Bridging computational social science and AI — testing whether LLM agents can reproduce well-documented human group dynamics from a controlled narrative scenario.

## Tech Stack
- **Simulation**: Python, AsyncIO, Pydantic (strict JSON contract, immutable state)
- **LLMs**: LiteLLM (OpenAI, Anthropic, Gemini, Mistral, Ollama, vLLM…), with retries, fallback model, per-provider concurrency cap and cost accounting
- **Analysis**: NumPy, SciPy, NetworkX, Matplotlib
- **Quality**: pytest, ruff, GitHub Actions

## Key Features
- 12 juror personas; prompts never name the film, so the models have to deliberate rather than recall it
- Interchangeable backends: real LLMs, an offline heuristic baseline, or a replay of a recorded run
- Variants: one model per juror, juror ablation, secret vote
- Metrics comparing each run, and each batch of runs, with the film
- Published baseline figures pinned by a non-regression test

## Skills Demonstrated
- Computational social science methodology
- Multi-LLM orchestration
- Experimental design and reproducibility (seeded runs, replayable records)
- Immutable state management in agent systems

## Category
`AI/ML` · `Research` · `Simulation` · `Multi-Agent Systems`

## Status
In progress — built and tested, no LLM run yet

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: private repository for now
