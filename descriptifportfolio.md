# 12 Angry Men — Computational Reproduction

## Tagline
Reproducing the jury dynamics of the 1957 film "12 Angry Men" with 12 LLM agents mapped to juror personalities.

## Description
A multi-agent simulation of the jury deliberation in "12 Angry Men". Twelve jurors, each played by an LLM with a persona, vote, deliberate in rounds and reach a verdict or a hung jury. Their vote dynamics are compared with the film's seven formal votes (DTW distance, Spearman correlation of the switching order, tipping point, the dissident's holdout, pivotal arguments found). Every run is saved with its raw model outputs and can be replayed identically without calling a model.

First LLM batch: 10 juries of gemini-3.5-flash (Vertex AI) over 12 deliberation rounds, about $10 of API calls. The juries move one way towards not guilty, with Juror 9 among the first to join Juror 8 and Jurors 3 and 10 holding out last, as in the film, but more slowly: about 10 to 2 after 12 rounds, and no unanimous verdict (DTW to the film 7.6 ± 1.6, against 20.5 for an offline heuristic baseline). In a second batch of 9 juries, three Gemini models were permuted between the seats (about $4): the switching order holds (Spearman 0.90, against 0.88) and depends on the persona far more than on the model (85 % and 1 % of the spread). One model family only, and the personas follow the film's characters. See the README.

## Motivation
Bridging computational social science and AI — testing whether LLM agents can reproduce well-documented human group dynamics from a controlled narrative scenario.

## Tech Stack
- **Simulation**: Python, AsyncIO, Pydantic (strict JSON contract, immutable state)
- **LLMs**: Gemini on Vertex AI (standard-library client) and LiteLLM (OpenAI, Anthropic, Mistral, Ollama, vLLM…), with retries, fallback model, per-provider concurrency cap and cost accounting
- **Analysis**: NumPy, SciPy, NetworkX, Matplotlib
- **Quality**: pytest, ruff, GitHub Actions

## Key Features
- 12 juror personas; prompts never name the film (a model may still recognise it)
- Interchangeable backends: real LLMs, an offline heuristic baseline, or a replay of a recorded run
- Variants: models permuted between the seats (run), juror ablation and secret vote (not run yet)
- Metrics comparing each run, and each batch of runs, with the film
- Published figures pinned by tests: the baseline is regenerated, the 19 LLM runs are replayed from their raw answers

## Skills Demonstrated
- Computational social science methodology
- Multi-LLM orchestration
- Experimental design and reproducibility (seeded runs, replayable records)
- Immutable state management in agent systems

## Category
`AI/ML` · `Research` · `Simulation` · `Multi-Agent Systems`

## Status
In progress — built and tested, two LLM batches run (three Gemini models, 19 runs)

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: https://github.com/yanimohellebi26/12_angry_man_reproduction
