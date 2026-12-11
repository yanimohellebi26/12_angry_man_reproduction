"""Figure for the README: not-guilty votes per vote, the film vs a batch of runs.

    python scripts/plot_trajectories.py results/heuristic-12r.json \
        --label "Offline baseline (no LLM)" --out docs/img/trajectories

Writes <out>-light.png and <out>-dark.png. Needs matplotlib (pip install -e '.[plot]').
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "film": "#257de0", "sim": "#f47230"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "film": "#338ced", "sim": "#e76624"},
}


def load(path: Path) -> tuple[list[int], np.ndarray, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [[int(x) for x in r["not_guilty_trajectory"].split()] for r in data["runs"]]
    width = max(len(r) for r in rows)
    # A run that stopped early on unanimity keeps its final count.
    table = np.array([r + [r[-1]] * (width - len(r)) for r in rows], dtype=float)
    return data["film"]["not_guilty_trajectory"], table, len(rows)


def draw(film: list[int], table: np.ndarray, n_runs: int, label: str, theme: str, out: Path) -> None:
    c = THEMES[theme]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])

    x_sim = np.arange(table.shape[1])
    mean = table.mean(axis=0)
    low, high = np.percentile(table, [10, 90], axis=0)
    ax.fill_between(x_sim, low, high, color=c["sim"], alpha=0.16, linewidth=0)
    ax.plot(x_sim, mean, color=c["sim"], linewidth=2, solid_capstyle="round")
    x_film = np.arange(len(film))
    ax.plot(x_film, film, color=c["film"], linewidth=2, linestyle=(0, (4, 3)),
            marker="o", markersize=7, markerfacecolor=c["film"],
            markeredgecolor=c["surface"], markeredgewidth=1.5)

    # Direct labels at the line ends, in text ink (identity comes from the line beside).
    ax.annotate("Film (7 formal votes)", (x_film[-1], film[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=c["ink"], fontsize=10)
    ax.annotate(f"{label}\nmean of {n_runs} runs, band 10th-90th pct",
                (x_sim[-1], mean[-1]), xytext=(-4, -22), textcoords="offset points",
                ha="right", va="top", color=c["ink"], fontsize=9.5)

    ax.set_ylim(0, 12.6)
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_xlim(-0.3, max(x_sim[-1], x_film[-1]) + 0.3)
    ax.set_xticks(range(0, int(max(x_sim[-1], x_film[-1])) + 1))
    ax.grid(axis="y", color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["axis"])
    ax.tick_params(colors=c["ink2"], length=0, pad=6)
    ax.set_xlabel("Vote number (0 = initial vote; simulation: one vote per deliberation round)",
                  color=c["ink2"], labelpad=8)
    ax.set_ylabel("Jurors voting not guilty", color=c["ink2"], labelpad=8)
    fig.suptitle("Not-guilty votes over the deliberation: the film and the offline baseline",
                 x=0.07, y=0.97, ha="left", color=c["ink"], fontsize=12, fontweight="bold")
    fig.text(0.07, 0.905, "A film vote and a simulated round are not the same unit of time. "
             "No LLM jury has been run yet.", ha="left", color=c["ink2"], fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=c["surface"])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("summary", type=Path)
    parser.add_argument("--label", default="Simulation")
    parser.add_argument("--out", type=Path, default=Path("docs/img/trajectories"))
    args = parser.parse_args()
    film, table, n = load(args.summary)
    for theme in THEMES:
        target = args.out.with_name(f"{args.out.name}-{theme}.png")
        draw(film, table, n, args.label, theme, target)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
