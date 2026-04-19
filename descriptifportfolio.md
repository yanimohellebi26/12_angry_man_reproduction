# 12 Angry Men — Computational Reproduction

## Tagline
Reproducing the jury dynamics of the 1957 film "12 Angry Men" with 12 LLM agents mapped to juror personalities.

## Description
A multi-agent simulation that computationally reproduces the social influence dynamics from the classic film "12 Angry Men." 12 LLM agents (6 local, 6 API-based) are assigned film-accurate personality prompts and debate a jury verdict across ~450 simulation runs. Results are validated against the film's ground truth using DTW, Spearman correlation, and semantic analysis.

## Motivation
Bridging computational social science and AI — validating whether LLM agents can reproduce well-documented human group dynamics from a controlled narrative scenario.

## Tech Stack
- **Backend**: Python, FastAPI, AsyncIO
- **AI/ML**: LiteLLM (multi-provider), Pydantic
- **Analysis**: NumPy, SciPy, NetworkX, Matplotlib
- **Architecture**: Immutable state pattern, shared orchestrator engine

## Key Features
- 12 LLM agents with film-accurate personality prompts (juror archetypes)
- 5 experimental configurations (faithful, permutation, homogeneous, ablation, secret vote)
- Formal comparison with ground truth film analysis via statistical metrics
- Shared orchestrator/router engine reusable across multi-agent projects
- ~450 simulation runs with reproducible results

## Skills Demonstrated
- Computational social science methodology
- Multi-LLM orchestration (OpenAI, Anthropic, Google, local models)
- Experimental design and statistical validation
- Immutable state management in agent systems

## Category
`AI/ML` · `Research` · `Simulation` · `Multi-Agent Systems`

## Status
In Progress

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: https://github.com/yanimohellebi26/12_angry_man_reproduction
