PY ?= python3

.PHONY: install test lint demo replay baseline

install:  ## core + dev tools (add ,llm for real LLM jurors, ,plot for figures)
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

demo:  ## one run with the offline baseline: 12 jurors, initial vote, 3 rounds, verdict
	$(PY) -m jury_sim run --backend heuristic --seed 0 --out runs/demo.json --transcript

replay:  ## re-execute the committed example from its JSON, without any model
	$(PY) -m jury_sim replay runs/examples/heuristic_seed0.json

baseline:  ## the offline baseline results quoted in the README
	$(PY) -m jury_sim batch --backend heuristic --runs 200 --rounds 3 --out-dir runs/heuristic-3r --quiet --title "Heuristic baseline, 3 deliberation rounds"
	$(PY) -m jury_sim batch --backend heuristic --runs 200 --rounds 12 --out-dir runs/heuristic-12r --quiet --title "Heuristic baseline, 12 deliberation rounds"
