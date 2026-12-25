PY ?= python3

# LLM jury (Gemini on Vertex AI; needs VERTEX_API_KEY and VERTEX_PROJECT in .env)
LLM_MODEL ?= vertex/gemini-3.5-flash
LLM_EFFORT ?= minimal
LLM_RUNS ?= 10
LLM_ROUNDS ?= 12
LLM_SEED ?= 0
LLM_OUT ?= runs/llm-gemini35flash-12r
# Permuted variant: three models share the seats (use a multiple of 3 runs)
PERMUTED_MODELS ?= vertex/gemini-3.5-flash vertex/gemini-3.5-flash-lite vertex/gemini-3.1-flash-lite
PERMUTED_OUT ?= runs/llm-permuted-12r

.PHONY: install test lint demo replay baseline llm llm-analyze permuted permuted-analyze site-data site-test site

install:  ## core + dev tools (add ,llm for real LLM jurors, ,plot for figures)
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

demo:  ## one run with the offline baseline: 12 jurors, initial vote, 3 rounds, verdict
	$(PY) -m jury_sim run --backend heuristic --seed 0 --out runs/demo.json --transcript

replay:  ## re-execute committed runs from their JSON, without any model
	$(PY) -m jury_sim replay runs/examples/heuristic_seed0.json
	$(PY) -m jury_sim replay runs/llm-gemini35flash-12r/run_0000.json

baseline:  ## the offline baseline results quoted in the README
	$(PY) -m jury_sim batch --backend heuristic --runs 200 --rounds 3 --out-dir runs/heuristic-3r --quiet --title "Heuristic baseline, 3 deliberation rounds"
	$(PY) -m jury_sim batch --backend heuristic --runs 200 --rounds 12 --out-dir runs/heuristic-12r --quiet --title "Heuristic baseline, 12 deliberation rounds"

llm:  ## LLM jury runs, seeds LLM_SEED..LLM_SEED+LLM_RUNS-1 (paid API calls: up to 12 x (LLM_ROUNDS+1) per run)
	$(PY) -m jury_sim batch --backend llm --model $(LLM_MODEL) --reasoning-effort $(LLM_EFFORT) --runs $(LLM_RUNS) --rounds $(LLM_ROUNDS) --seed $(LLM_SEED) --concurrency 12 --out-dir $(LLM_OUT) --prefix gemini-flash- --title "$(LLM_MODEL), $(LLM_ROUNDS) rounds"

llm-analyze:  ## recompute results/ from the recorded LLM runs (no API call)
	$(PY) -m jury_sim analyze runs/llm-gemini35flash-12r/run_*.json --out results/llm-gemini35flash-12r --title "LLM jury: gemini-3.5-flash (thinking minimal), 12 deliberation rounds"

permuted:  ## the permuted variant, same settings as `llm` (paid API calls, about $$0.5 per run)
	$(PY) -m jury_sim batch --backend llm --permute-models $(PERMUTED_MODELS) --reasoning-effort $(LLM_EFFORT) --runs $(LLM_RUNS) --rounds $(LLM_ROUNDS) --seed $(LLM_SEED) --concurrency 12 --out-dir $(PERMUTED_OUT) --prefix permuted- --title "Permuted models, $(LLM_ROUNDS) rounds"

permuted-analyze:  ## recompute the results/ of the permuted variant (no API call)
	$(PY) -m jury_sim analyze runs/llm-permuted-12r/run_*.json --out results/llm-permuted-12r --title "LLM jury: three Gemini models permuted between the seats, 12 deliberation rounds"
	$(PY) -m jury_sim by-model runs/llm-permuted-12r/run_*.json --out results/llm-permuted-12r-by-model --title "Permuted models: juror and model effects"

site-data:  ## rebuild site/data/ (the replay page) from the recorded LLM runs
	$(PY) scripts/build_site_data.py

site-test:  ## the page's own logic (needs Node 20+)
	node --test tests/site.test.mjs

site:  ## serve the replay page on http://localhost:8012
	$(PY) -m http.server 8012 --bind 127.0.0.1 --directory site
