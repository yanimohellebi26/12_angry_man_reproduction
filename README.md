# 12 Angry Men — computational reproduction

[![CI](https://github.com/yanimohellebi26/12_angry_man_reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/12_angry_man_reproduction/actions/workflows/ci.yml)

Twelve jurors, each played by an LLM with a persona, deliberate a murder trial.
The question is whether the vote dynamics they produce resemble those of the 1957
film *12 Angry Men*: one dissident, then a slow cascade from 11–1 for guilty to a
unanimous not guilty.

> **Status.** The simulation, the metrics and the replay are built and tested.
> **No LLM jury has been run yet.** The only figures in this README come from an
> offline heuristic baseline (no LLM). It exercises the whole pipeline and serves
> as a point of comparison. LLM runs need a GPU server or API keys, and have not
> been done.

## The question

Can LLM agents given nothing but a temperament and the trial record reproduce a
well-documented piece of group dynamics? Concretely, against the film's seven
formal votes:

| Formal vote | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Not guilty | 1 | 2 | 4 | 6 | 9 | 11 | 12 |

- Does the jury move towards not guilty at all, and how fast?
- Do the jurors switch in the film's order (Juror 9 first, Juror 3 last)?
- Does Juror 8 hold out alone at first?
- Do the jurors find the arguments that turn the film around (the knife is not
  unique, the train's noise, the old man's limp, the woman's glasses…)?

## Protocol

**Jurors.** Twelve personas (`src/jury_sim/jurors.py`) follow the character table
of the project spec (`Projet2_12_Angry_Men_Reproduction.pdf`). Eleven lean guilty,
Juror 8 is unsure. Prompts never name the film, its author or its actors, and only
describe temperaments: no prompt says when or why a juror changes his vote (a
test enforces this). The trial record states the facts heard in court. The
arguments that overturn them have to be found by the jurors.

**A run.** An initial vote, then *N* deliberation rounds (3 by default). In each
round, all jurors answer in parallel. Each one sees the previous rounds: the last
two in full, older ones as vote tallies only, so that small local models can
follow a long deliberation. Each answer is a strict JSON object: a statement, a
vote, a conviction from 1 to 10, the jurors addressed and the arguments used.
An invalid answer gets one correction retry. A juror whose answer stays unusable
keeps his previous vote, and the turn is counted as failed. The run stops early on
unanimity. The verdict is the unanimous vote of the last round, otherwise a hung
jury.

**Backends.** The same orchestrator and JSON parser serve three sources of answers:

| Backend | What answers | Use |
|---|---|---|
| `llm` | One LiteLLM call per turn (OpenAI, Anthropic, Gemini, Mistral, Ollama, vLLM…), with retries, a fallback model and a cost count | the experiment |
| `heuristic` | A seeded social-influence model, no LLM: each juror's belief moves with new defence arguments and with the majority, weighted by three hand-set traits | baseline, tests, CI |
| `replay` | The raw outputs stored in a run's JSON | re-executing a recorded run without calling any model |

Every run is saved as JSON with each raw model output. `jury-sim replay` re-runs it
through the parser and the orchestrator and checks that the result is identical.

**Variants.** `--vote-mode secret` (the transcript shows tallies, not individual
votes), `--without 8` (ablation), `--mapping` (one model per juror, for the
faithful, permuted or homogeneous configurations of the spec).

**Metrics** (`src/jury_sim/analysis.py`), per run and over a batch:

- the not-guilty trajectory and the switches per round, in both directions;
- the DTW distance between that trajectory and the film's seven votes. DTW is used
  because a simulated round and a formal vote in the film are not the same unit
  of time. 0 means the same trajectory; the value grows with the length of the run,
  so only compare runs with the same number of rounds;
- the Spearman correlation between the order in which jurors switch to not guilty
  in the run and in the film;
- the share of runs reaching 6 not-guilty votes, and how many votes Juror 8 spends
  in the not-guilty minority;
- the pivotal arguments found, by lexical detection (approximate by design).

The metrics are checked on a scripted run that replays the film vote by vote: it
scores DTW 0 and Spearman 1 (`tests/test_analysis.py`).

## Results: the offline baseline

200 runs (seeds 0–199) of the heuristic backend, with 3 and with 12 deliberation
rounds. Full summaries: [`results/heuristic-3r.md`](results/heuristic-3r.md),
[`results/heuristic-12r.md`](results/heuristic-12r.md).

| | 3 rounds | 12 rounds | Film |
|---|---|---|---|
| Verdicts (not guilty / guilty / hung) | 0 / 0 / 200 | 0 / 1 / 199 | not guilty |
| Mean not-guilty votes at the end | 1.65 | 5.03 | 12 |
| Runs reaching 6 not-guilty votes | 0 % | 55 % | yes (4th vote) |
| DTW to the film (mean ± sd) | 34.3 ± 4.2 | 20.5 ± 6.3 | 0 |
| Spearman of the switching order (mean) | 0.65 (102 runs where defined) | 0.75 (199 runs) | 1 |
| Votes Juror 8 spends in the minority | 4.0 of 4 | 9.8 of 13 | 3 of 7 |
| Failed turns | 0 % | 0 % | — |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/trajectories-dark.png">
  <img alt="Not-guilty votes per vote: the film rises from 1 to 12 in seven votes; the mean of 200 baseline runs rises slowly and levels off around 5 after about seven rounds." src="docs/img/trajectories-light.png">
</picture>

What this shows, and what it does not:

- The baseline moves towards not guilty, but much more slowly than the film. It
  levels off around five not-guilty votes and never reaches a not-guilty verdict.
  From round 7 on, some jurors switch back to guilty (0.2 to 0.3 per round on
  average), which never happens in the film.
- The positive Spearman says little. The baseline's traits (openness, conformity,
  stubbornness) were set by hand from the same character descriptions as the
  personas, so the switching order is partly built in.
- The pivotal-argument rates in the full summaries (50 to 100 %) mean nothing for
  this baseline: its defence lines are drawn from the film's list of arguments.
  The metric is meant for LLM jurors.

These figures are pinned by a test: `tests/test_published_results.py` regenerates
the 400 runs and requires the same summaries, field by field.

## Running it

Python 3.11 or later. The core needs no LLM SDK and no API key.

```bash
python -m pip install -e ".[dev]"   # add ,llm for real LLM jurors, ,plot for the figure
make test       # 43 tests
make lint       # ruff
make demo       # one offline run: 12 jurors, initial vote, 3 rounds, verdict
make replay     # re-execute the committed example run from its JSON
make baseline   # the 2 × 200 baseline runs above (a few seconds)
```

With real LLM jurors (not run yet; copy `.env.example` to `.env` for API keys):

```bash
python -m pip install -e ".[llm]"
# one local model for every juror (Ollama)
jury-sim run --backend llm --model ollama/qwen2.5:7b-instruct \
    --api-base http://localhost:11434 --rounds 12 --out runs/llm.json --transcript
# a batch, then the comparison with the film
jury-sim batch --backend llm --model ollama/qwen2.5:7b-instruct \
    --api-base http://localhost:11434 --runs 30 --rounds 12 --out-dir runs/llm-qwen7b
jury-sim analyze runs/llm-qwen7b/run_*.json --out results/llm-qwen7b
```

One model per juror goes in a mapping file passed with `--mapping`:

```json
{"default": "ollama/qwen2.5:7b-instruct", "fallback": null, "api_base": null,
 "json_mode": true, "jurors": {"8": "openai/gpt-4o-mini"}}
```

## Layout

```
src/jury_sim/
  simulation.py     orchestrator: initial vote, rounds, verdict, replay
  backends.py       LLM, heuristic baseline, replay
  core/router.py    LiteLLM router: retries, fallback, per-provider limits, cost
  core/json_extract.py  tolerant JSON extraction (<think> tags, code fences, prose)
  jurors.py         the 12 personas and the trial record
  prompts.py        transcript window, vote modes, JSON contract
  film.py           the film's votes, switching order and pivotal arguments
  analysis.py       metrics and aggregation
  cli.py            run, batch, replay, analyze
results/            published baseline summaries
runs/examples/      one recorded run, replayed in CI
scripts/plot_trajectories.py  the figure above
```

The router, the JSON extraction, the orchestration pattern and two metrics
(influence graph, convergence index) are adapted from the sibling project
*12 Angry Agents — geopolitics*. `PLAN.md` is the original, broader
implementation plan (in French).

## Limitations

- **No LLM results yet.** This is the main one: the repository answers "can this
  be measured, reproducibly?", not yet "do LLMs reproduce the film?".
- The heuristic baseline is a toy model with hand-set constants. Its sentences
  are templates, not deliberation.
- The models may know the film. Prompts never name it, but a model can still
  recognise the plot from the trial record and recite it rather than deliberate.
- A simulated round is not a formal vote in the film; DTW only partly corrects
  for this.
- Argument detection is a keyword match. The LLM-as-judge planned in `PLAN.md`
  is not implemented, nor are the personality-consistency measures.
- None of the five experiments of the spec (faithful, permutation, homogeneous,
  ablation, secret vote) has been run with LLMs. The CLI has the options they
  need (`--mapping`, `--without`, `--vote-mode`), but the model mappings of the
  faithful and permuted configurations are not written yet.

## License

MIT — see [`LICENSE`](LICENSE).
