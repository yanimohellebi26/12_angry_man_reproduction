"""Command line: run, batch, replay and analyse jury simulations.

    jury-sim run --backend heuristic --seed 1 --out runs/demo.json
    jury-sim run --backend llm --model ollama/qwen2.5:7b-instruct --out runs/llm.json
    jury-sim run --backend llm --model vertex/gemini-3.5-flash --reasoning-effort minimal
    jury-sim replay runs/demo.json --transcript
    jury-sim batch --backend heuristic --runs 200 --out-dir runs/heuristic
    jury-sim batch --backend llm --permute-models vertex/a vertex/b vertex/c --runs 9 --out-dir runs/p
    jury-sim by-model runs/p/run_*.json --out results/p-by-model
    jury-sim analyze runs/heuristic/run_*.json --markdown results/heuristic.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from jury_sim.analysis import aggregate, aggregate_markdown, analyse_run, film_reference
from jury_sim.backends import Backend, HeuristicBackend, LLMBackend
from jury_sim.core.router import LiteLLMRouter
from jury_sim.jurors import select_profiles
from jury_sim.models import NUM_JURORS, RoundRecord, RunConfig, RunRecord, VoteMode
from jury_sim.permutation import permuted_models, seat_effects, seat_effects_markdown
from jury_sim.simulation import JuryOrchestrator, replay
from jury_sim.storage import load_env_file, load_mapping, load_run, save_run


def _add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=("heuristic", "llm"), default="heuristic")
    p.add_argument("--model", help="LiteLLM model id for every juror, e.g. ollama/qwen2.5:7b-instruct")
    p.add_argument("--mapping", type=Path, help="JSON file mapping jurors to models")
    p.add_argument("--permute-models", nargs="+", metavar="MODEL",
                   help="share the seats between these models and permute them from seed to seed")
    p.add_argument("--fallback-model", help="model used when the primary one keeps failing")
    p.add_argument("--api-base", help="endpoint for local servers (Ollama, vLLM)")
    p.add_argument("--no-json-mode", action="store_true", help="do not request provider JSON mode")
    p.add_argument("--reasoning-effort", choices=("minimal", "low", "medium", "high"),
                   help="thinking budget of reasoning models (use minimal for vertex/gemini-3.5-flash)")
    p.add_argument("--concurrency", type=int, default=4,
                   help="simultaneous calls per provider (12 = a whole round at once)")
    p.add_argument("--rounds", type=int, default=3, help="deliberation rounds after the initial vote")
    p.add_argument("--vote-mode", choices=[m.value for m in VoteMode], default=VoteMode.PUBLIC.value)
    p.add_argument("--without", type=int, nargs="*", default=[], help="jurors to remove (ablation)")
    p.add_argument("--no-stop", action="store_true", help="keep deliberating after unanimity")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--context-rounds", type=int, default=2)


def _config_and_backend(args: argparse.Namespace, seed: int) -> tuple[RunConfig, Backend]:
    jurors = tuple(j for j in range(1, NUM_JURORS + 1) if j not in set(args.without))
    models: dict[int, str] = {}
    backend: Backend
    if args.backend == "llm":
        load_env_file()
        specs = load_mapping(
            list(jurors),
            mapping_file=args.mapping,
            model=args.model,
            fallback_model=args.fallback_model,
            api_base=args.api_base,
            json_mode=not args.no_json_mode,
            reasoning_effort=args.reasoning_effort,
            models=permuted_models(args.permute_models, jurors, seed) if args.permute_models else None,
        )
        models = {j: s.model for j, s in specs.items()}
        efforts = {s.reasoning_effort for s in specs.values()}
        effort = efforts.pop() if len(efforts) == 1 else None
        backend = LLMBackend(LiteLLMRouter(provider_concurrency=args.concurrency), specs)
    else:
        effort = None
        backend = HeuristicBackend(select_profiles(jurors), seed=seed)
    config = RunConfig(
        backend=args.backend,
        deliberation_rounds=args.rounds,
        vote_mode=VoteMode(args.vote_mode),
        stop_on_unanimity=not args.no_stop,
        jurors=jurors,
        models=models,
        reasoning_effort=effort,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        context_rounds=args.context_rounds,
        seed=seed,
    )
    return config, backend


def _print_round(rnd: RoundRecord) -> None:
    tally = rnd.tally()
    title = "initial vote" if rnd.round_num == 0 else f"round {rnd.round_num}"
    switched = [
        f"{t.juror_id}->{'NG' if t.response.vote.value == 'not_guilty' else 'G'}"
        for t in rnd.turns
        if t.changed_vote
    ]
    failed = [t.juror_id for t in rnd.turns if t.status in ("parse_error", "call_error")]
    line = f"{title:>14}: {tally.guilty:2d} guilty / {tally.not_guilty:2d} not guilty"
    if switched:
        line += f"   switches: {', '.join(switched)}"
    if failed:
        line += f"   unusable answers: {failed}"
    print(line)


def _print_transcript(record: RunRecord) -> None:
    for rnd in record.rounds:
        print(f"\n=== {'Initial vote' if rnd.round_num == 0 else f'Round {rnd.round_num}'} ===")
        for t in sorted(rnd.turns, key=lambda t: t.juror_id):
            print(f"Juror {t.juror_id:2d} [{t.response.vote.value}, {t.response.conviction}/10] "
                  f"{t.response.statement}")


def _print_summary(record: RunRecord) -> None:
    a = analyse_run(record)
    print(f"verdict: {a.verdict.value} | not-guilty trajectory {a.not_guilty_trajectory} "
          f"(film {film_reference()['not_guilty_trajectory']}) | DTW to film {a.dtw_to_film:.1f} "
          f"| switching-order Spearman {a.switch_order_spearman}")


def cmd_run(args: argparse.Namespace) -> int:
    config, backend = _config_and_backend(args, args.seed)
    record = asyncio.run(JuryOrchestrator(backend, config).run(on_round=_print_round))
    _print_summary(record)
    if args.transcript:
        _print_transcript(record)
    if args.out:
        print(f"saved {save_run(record, args.out)}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    analyses = []
    for i in range(args.runs):
        seed = args.seed + i
        config, backend = _config_and_backend(args, seed)
        record = asyncio.run(JuryOrchestrator(backend, config, run_id=f"{args.prefix}{seed:04d}").run())
        save_run(record, args.out_dir / f"run_{seed:04d}.json")
        analyses.append(analyse_run(record))
        if not args.quiet:
            print(f"run {i + 1}/{args.runs} seed={seed}: {record.verdict.value} "
                  f"{record.not_guilty_trajectory()}")
    _write_aggregate(analyses, args.out_dir / "summary", title=args.title or str(args.out_dir))
    return 0


def _write_aggregate(analyses: list, stem: Path, *, title: str) -> None:
    agg = aggregate(analyses)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # One compact line per run; the full per-run analysis is recomputed by `analyze`.
    runs = [
        {
            "run_id": a.run_id,
            "verdict": a.verdict.value,
            "not_guilty_trajectory": " ".join(map(str, a.not_guilty_trajectory)),
            "dtw_to_film": a.dtw_to_film,
            "switch_order_spearman": a.switch_order_spearman,
        }
        for a in analyses
    ]
    payload = {"aggregate": agg.model_dump(mode="json"), "film": film_reference(), "runs": runs}
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown = aggregate_markdown(agg, title=title)
    stem.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


def cmd_replay(args: argparse.Namespace) -> int:
    original = load_run(args.file)
    replayed = asyncio.run(replay(original))
    for rnd in replayed.rounds:
        _print_round(rnd)
    _print_summary(replayed)
    if args.transcript:
        _print_transcript(replayed)
    if replayed.model_dump() != original.model_dump():
        print("replay DIFFERS from the recorded run", file=sys.stderr)
        return 1
    print("replay identical to the recorded run")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    analyses = [analyse_run(load_run(path)) for path in args.files]
    stem = args.out or Path("results") / "summary"
    _write_aggregate(analyses, stem, title=args.title or "Analysis")
    return 0


def cmd_by_model(args: argparse.Namespace) -> int:
    effects = seat_effects([load_run(path) for path in args.files])
    markdown = seat_effects_markdown(effects, title=args.title or "Juror and model effects")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(effects.model_dump_json(indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jury-sim", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="one simulation")
    _add_run_options(run)
    run.add_argument("--out", type=Path, help="write the replayable JSON here")
    run.add_argument("--transcript", action="store_true", help="print every statement")
    run.set_defaults(func=cmd_run)

    batch = sub.add_parser("batch", help="many simulations (seeds seed..seed+runs-1)")
    _add_run_options(batch)
    batch.add_argument("--runs", type=int, default=50)
    batch.add_argument("--out-dir", type=Path, required=True)
    batch.add_argument("--prefix", default="", help="prefix of run ids")
    batch.add_argument("--title", help="title of the summary")
    batch.add_argument("--quiet", action="store_true")
    batch.set_defaults(func=cmd_batch)

    rep = sub.add_parser("replay", help="re-execute a recorded run without calling any model")
    rep.add_argument("file", type=Path)
    rep.add_argument("--transcript", action="store_true")
    rep.set_defaults(func=cmd_replay)

    ana = sub.add_parser("analyze", help="compare recorded runs with the film")
    ana.add_argument("files", type=Path, nargs="+")
    ana.add_argument("--out", type=Path, help="output stem: writes <stem>.json and <stem>.md")
    ana.add_argument("--title")
    ana.set_defaults(func=cmd_analyze)

    bym = sub.add_parser("by-model", help="permuted runs: is it the juror or the model that decides?")
    bym.add_argument("files", type=Path, nargs="+")
    bym.add_argument("--out", type=Path, required=True, help="output stem (.json and .md)")
    bym.add_argument("--title")
    bym.set_defaults(func=cmd_by_model)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
