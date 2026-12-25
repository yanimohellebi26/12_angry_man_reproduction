# 12 Angry Men — computational reproduction

[![CI](https://github.com/yanimohellebi26/12_angry_man_reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/12_angry_man_reproduction/actions/workflows/ci.yml)

**Replay page: [twelve-ai-jurors.vercel.app](https://twelve-ai-jurors.vercel.app)** (or `make site`, then <http://localhost:8012>): pick one of the ten recorded
juries, step through its thirteen votes, read what each juror says and follow the
not-guilty count against the film's.

![The replay page: a jury table seen from above, folded ballots in front of twelve numbered chairs, the statement of Juror 9 and the not-guilty curve against the film's](docs/img/replay.png)

Twelve jurors, each played by an LLM with a persona, deliberate a murder trial.
The question is whether the vote dynamics they produce resemble those of the 1957
film *12 Angry Men*: one dissident, then a slow cascade from 11–1 for guilty to a
unanimous not guilty.

> **Status.** The simulation, the metrics and the replay are built and tested.
> Two LLM batches have been run over 12 deliberation rounds (December 2026, about
> $14 of API calls): 10 juries of `gemini-3.5-flash`, then 9 juries that share the
> seats between three Gemini models. All 19 runs are committed with every raw
> answer and are replayed by the tests. The experiments of the spec (six model
> families, 50 runs or more each, ablation, secret vote) have not been run.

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
faithful, permuted or homogeneous configurations of the spec), `--permute-models`
(several models share the seats, permuted from one seed to the next).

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

## Results

The main comparison sets an LLM jury (10 runs) against the offline heuristic
baseline (200 runs, seeds 0–199), both with 12 deliberation rounds. A second LLM
batch, with [permuted models](#does-it-depend-on-one-model), follows. Full summaries:
[`results/llm-gemini35flash-12r.md`](results/llm-gemini35flash-12r.md),
[`results/llm-permuted-12r.md`](results/llm-permuted-12r.md),
[`results/heuristic-12r.md`](results/heuristic-12r.md),
[`results/heuristic-3r.md`](results/heuristic-3r.md) (baseline with 3 rounds).

**LLM jury.** All twelve jurors are `gemini-3.5-flash` on Vertex AI, thinking
effort `minimal`, temperature 0.7, public votes. Each run is 12 jurors × 13 votes
= 156 calls; the 10 runs cost $10.15 (1,560 calls, 5.3 M input and 0.25 M output
tokens). No call failed and no answer needed a correction retry.

| | LLM jury, 12 rounds | Baseline, 12 rounds | Baseline, 3 rounds | Film |
|---|---|---|---|---|
| Runs | 10 | 200 | 200 | — |
| Verdicts (not guilty / guilty / hung) | 0 / 0 / 10 | 0 / 1 / 199 | 0 / 0 / 200 | not guilty |
| Mean not-guilty votes at the end | 10.4 | 5.03 | 1.65 | 12 |
| Runs reaching 6 not-guilty votes | 100 % | 55 % | 0 % | yes (4th vote) |
| Switches back to guilty | none | 0.2–0.3 per round from round 7 | none | none |
| DTW to the film (mean ± sd) | 7.6 ± 1.6 | 20.5 ± 6.3 | 34.3 ± 4.2 | 0 |
| Spearman of the switching order (mean) | 0.88 (10 runs) | 0.75 (199 runs) | 0.65 (102 runs) | 1 |
| Votes Juror 8 spends in the minority | 7.6 of 13 | 9.8 of 13 | 4.0 of 4 | 3 of 7 |
| Failed turns | 0 % | 0 % | 0 % | — |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/trajectories-dark.png">
  <img alt="Not-guilty votes per vote. The film rises from 1 to 12 in seven votes. The LLM jury (mean of 10 runs) stays at 1 for two rounds, then climbs steadily to about 10 after 12 rounds. The offline baseline (mean of 200 runs) rises slowly and levels off around 5." src="docs/img/trajectories-light.png">
</picture>

What the LLM runs show:

- **The direction and the shape match the film, the speed does not.** Every run
  moves one way, towards not guilty, with no juror switching back. Juror 8 is
  alone at the initial vote and through the first two rounds in all 10 runs. The
  juries reach six not-guilty votes around round 8; the film does it at its
  fourth vote. After 12 rounds the juries stand at 10–2 (6 runs) or 11–1 (4 runs):
  none reaches the unanimous not-guilty verdict, so all 10 count as hung.
- **The holdouts are the film's.** Juror 9 is among the first to join Juror 8 in
  all 10 runs (Juror 5 in 7 of them). Juror 3 still votes guilty at the end of 9
  runs and Juror 10 at the end of 7; every other juror switches in every run. In
  the film, Juror 9 switches first and Juror 3 last.
- **Arguments.** Jurors voting not guilty use the knife, the train noise, the old
  man's limp and the woman's eyesight in every run, the wound angle in 9, the
  boy's memory under stress in 6, and the "I'm going to kill you" figure of speech
  in 1. Detection is a keyword match, and the trial record states the raw facts
  behind several of these arguments (the stroke, the passing train, the woman
  rubbing her nose, the downward wound). "Found" means "used to argue for
  acquittal", not "discovered".

What these numbers cannot tell apart:

- **Personas or film knowledge?** The personas follow the film's characters (a
  wise old man, an angry father estranged from his son, a bigot). A close
  switching order may come from those descriptions rather than from the
  deliberation. The model may also know the film. Juror 7's persona only has
  "tickets to tonight's ball game", yet in all 10 runs he names the Yankees, a
  detail no prompt gives: the model takes it from the New York setting or from
  the film, and this experiment cannot tell which.
- **Longer or hotter runs.** There is no second temperature and no run longer
  than 12 rounds.

### Does it depend on one model?

Nine more juries share the twelve seats between `gemini-3.5-flash`,
`gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`, four seats each, with the
settings above. The seats are permuted so that each juror is played three times by
each model. 1,405 calls, $3.94, no failed turn, one correction retry.

| | One model (10 runs) | Three models, permuted (9 runs) |
|---|---|---|
| Verdicts | 10 hung | 9 hung |
| Mean not-guilty votes at the end | 10.4 | 9.4 |
| Runs reaching 6 not-guilty votes | 100 % | 100 % |
| DTW to the film (mean ± sd) | 7.6 ± 1.6 | 9.7 ± 2.5 |
| Spearman of the switching order (mean) | 0.88 | 0.90 |
| Juror 9 among the first to join Juror 8 | 10 of 10 | 7 of 9 |
| Jurors 3 and 10 both guilty at the end | 6 of 10 | 9 of 9 |
| Switches back to guilty | 0 | 3, all by Juror 12, in 2 runs |

Three criteria were committed before the runs
([`permutation.py`](src/jury_sim/permutation.py)), and all three are met: every
jury reaches six not-guilty votes, the mean Spearman is at least 0.7 (the lowest
run is at 0.82), and the juror explains more of the switching times than the model
does. The juror accounts for 85 % of their spread and the model for 1 %
([table per juror and model](results/llm-permuted-12r-by-model.md)). With 11
jurors and 3 models over 99 seats, chance alone would give about 10 % and 2 %.

So the switching order does not come from `gemini-3.5-flash` alone. It follows the
persona, whichever of the three models plays it, which also means that it says
little about the deliberation itself. The final count and the distance to the film
move more: one mixed jury stops at 7–5.

The Yankees are a model's habit: Juror 7 names them in the three juries where
`gemini-3.5-flash` plays him and in none of the other six.

All three models come from Google and may share training data, including what they
know of the film. A model from another family has not been tried.

### The baseline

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

These figures are pinned by tests: `tests/test_published_results.py` regenerates
the 400 baseline runs and requires the same summaries, field by field. For the
LLM juries, which cannot be regenerated identically, it replays the 19 recorded
runs from their raw answers and recomputes the published summaries from them.

## Running it

Python 3.11 or later. The core needs no LLM SDK and no API key.

```bash
python -m pip install -e ".[dev]"   # add ,llm for real LLM jurors, ,plot for the figure
make test       # 62 tests, no network
make lint       # ruff
make demo       # one offline run: 12 jurors, initial vote, 3 rounds, verdict
make replay     # re-execute a recorded baseline run and a recorded LLM run from their JSON
make baseline   # the 2 × 200 baseline runs above (a few seconds)
make site       # the replay page on http://localhost:8012
make site-data  # rebuild its data from the recorded runs
make site-test  # its totals against results/ (Node 20 or later)
```

With real LLM jurors (copy `.env.example` to `.env` for API keys). The published
LLM runs used Gemini on Vertex AI, which needs no extra package
(`src/jury_sim/core/vertex.py` uses the standard library only):

```bash
# VERTEX_API_KEY and VERTEX_PROJECT in .env; about $1 per 12-round run
make llm LLM_RUNS=10   # = jury-sim batch --backend llm --model vertex/gemini-3.5-flash \
                       #     --reasoning-effort minimal --rounds 12 --concurrency 12 ...
make llm-analyze       # results/ from the recorded runs, no API call
make permuted LLM_RUNS=9   # three models permuted between the seats, about $0.45 per run
make permuted-analyze      # its results/, no API call
```

Any other provider goes through LiteLLM:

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
  core/vertex.py    Gemini on Vertex AI with the standard library (vertex/<model>)
  core/json_extract.py  tolerant JSON extraction (<think> tags, code fences, prose)
  jurors.py         the 12 personas and the trial record
  prompts.py        transcript window, vote modes, JSON contract
  film.py           the film's votes, switching order and pivotal arguments
  analysis.py       metrics and aggregation
  permutation.py    models permuted between the seats, juror and model effects
  cli.py            run, batch, replay, analyze, by-model
results/            published summaries (baseline and LLM juries)
runs/examples/      one recorded baseline run, replayed in CI
runs/llm-gemini35flash-12r/  the 10 recorded LLM runs (every raw answer), replayed by the tests
runs/llm-permuted-12r/       the 9 recorded runs with permuted models, replayed by the tests
scripts/plot_trajectories.py  the figure above
scripts/build_site_data.py    site/data/ from the recorded runs
site/               the replay page: static HTML, CSS and JavaScript, no build, no model call
```

The router, the JSON extraction, the orchestration pattern and two metrics
(influence graph, convergence index) are adapted from the sibling project
*12 Angry Agents — geopolitics*. `PLAN.md` is the original, broader
implementation plan (in French).

## Limitations

- **One model family, 19 runs.** The LLM results cover three Gemini models with
  one set of parameters (thinking `minimal`, temperature 0.7, 12 rounds). They show
  that these juries follow the film's direction and order, not that "LLMs"
  reproduce the film.
- The heuristic baseline is a toy model with hand-set constants. Its sentences
  are templates, not deliberation.
- The models may know the film. Prompts never name it, but a model can still
  recognise the plot from the trial record and recite it rather than deliberate
  (see the Yankees detail above).
- The personas follow the film's characters, so a matching switching order
  partly reflects how the jurors were described.
- A simulated round is not a formal vote in the film; DTW only partly corrects
  for this.
- Argument detection is a keyword match. The LLM-as-judge planned in `PLAN.md`
  is not implemented, nor are the personality-consistency measures.
- None of the five experiments of the spec has been run as specified. The two LLM
  batches are small versions of the homogeneous and permuted ones, on Gemini only.
  The faithful mapping (one model family per group of jurors), the ablation and the
  secret vote remain; the CLI has the options they need (`--mapping`, `--without`,
  `--vote-mode`).

## License

MIT — see [`LICENSE`](LICENSE). The page's typeface, Libre Franklin, is under the SIL
Open Font License ([`site/fonts/OFL.txt`](site/fonts/OFL.txt)).
