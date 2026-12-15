"""Figure for the README: not-guilty votes per vote, the film vs batches of runs.

    python scripts/plot_trajectories.py \
        results/llm-gemini35flash-12r.json --label "LLM jury (gemini-3.5-flash)" \
        results/heuristic-12r.json --label "Offline baseline (no LLM)" \
        --out docs/img/trajectories

Each summary is drawn as its mean with a 10th-90th percentile band; the first one
is the highlighted series. Writes <out>-light.png and <out>-dark.png. Needs
matplotlib (pip install -e '.[plot]').
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "film": "#257de0", "series": ("#f47230", "#8f8f8f")},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "film": "#338ced", "series": ("#e76624", "#7a7a7a")},
}


def load(path: Path) -> tuple[list[int], np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [[int(x) for x in r["not_guilty_trajectory"].split()] for r in data["runs"]]
    width = max(len(r) for r in rows)
    # A run that stopped early on unanimity keeps its final count.
    table = np.array([r + [r[-1]] * (width - len(r)) for r in rows], dtype=float)
    return data["film"]["not_guilty_trajectory"], table


def draw(film: list[int], series: list[tuple[str, np.ndarray]], theme: str, out: Path) -> None:
    c = THEMES[theme]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])

    last_x = len(film) - 1
    # Draw the secondary series first so the highlighted one sits on top.
    drawn = list(enumerate(zip(series, c["series"], strict=False)))
    for i, ((label, table), colour) in reversed(drawn):
        x = np.arange(table.shape[1])
        mean = table.mean(axis=0)
        low, high = np.percentile(table, [10, 90], axis=0)
        ax.fill_between(x, low, high, color=colour, alpha=0.16, linewidth=0)
        ax.plot(x, mean, color=colour, linewidth=2, solid_capstyle="round")
        # Direct labels in text ink (identity comes from the line beside them): the
        # highlighted series above-left of its rise, the other one under its end.
        text = f"{label}\nmean of {len(table)} runs, band 10th-90th pct"
        if i == 0:
            k = int(len(x) * 0.75)
            ax.annotate(text, (x[k], mean[k]), xytext=(-12, 10), textcoords="offset points",
                        ha="right", va="bottom", color=c["ink"], fontsize=9.5)
        else:
            ax.annotate(text, (x[-1], mean[-1]), xytext=(-4, -14), textcoords="offset points",
                        ha="right", va="top", color=c["ink"], fontsize=9.5)
        last_x = max(last_x, x[-1])

    x_film = np.arange(len(film))
    ax.plot(x_film, film, color=c["film"], linewidth=2, linestyle=(0, (4, 3)),
            marker="o", markersize=7, markerfacecolor=c["film"],
            markeredgecolor=c["surface"], markeredgewidth=1.5)
    ax.annotate("Film (7 formal votes)", (x_film[-1], film[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=c["ink"], fontsize=10)

    ax.set_ylim(0, 12.6)
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_xlim(-0.3, last_x + 0.3)
    ax.set_xticks(range(0, int(last_x) + 1))
    ax.grid(axis="y", color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["axis"])
    ax.tick_params(colors=c["ink2"], length=0, pad=6)
    ax.set_xlabel("Vote number (0 = initial vote; simulation: one vote per deliberation round)",
                  color=c["ink2"], labelpad=8)
    ax.set_ylabel("Jurors voting not guilty", color=c["ink2"], labelpad=8)
    fig.suptitle("Not-guilty votes over the deliberation", x=0.07, y=0.97, ha="left",
                 color=c["ink"], fontsize=12, fontweight="bold")
    fig.text(0.07, 0.905, "A film vote and a simulated round are not the same unit of time.",
             ha="left", color=c["ink2"], fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=c["surface"])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--label", action="append", default=[],
                        help="one per summary, in the same order")
    parser.add_argument("--out", type=Path, default=Path("docs/img/trajectories"))
    args = parser.parse_intermixed_args()  # summaries and --label may alternate
    if len(args.summaries) > len(THEMES["light"]["series"]):
        parser.error("at most two summaries")
    labels = args.label + [p.stem for p in args.summaries[len(args.label):]]
    film: list[int] = []
    series = []
    for path, label in zip(args.summaries, labels, strict=False):
        film, table = load(path)
        series.append((label, table))
    for theme in THEMES:
        target = args.out.with_name(f"{args.out.name}-{theme}.png")
        draw(film, series, theme, target)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
