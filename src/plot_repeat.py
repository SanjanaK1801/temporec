"""Slide figures for the repeat and time-of-day analyses (TR-20).

    python src/plot_repeat.py

Reads results/repeat_switch/hstu_s*/summary.json (every HSTU seed run so far; bars are the mean)
and results/local_time.json, and writes to figures/:
  repeat_switch.png  HR@10 on replays and on new tracks: HSTU, the full-history bonus without and
                     with the switch (TempoRec v2), and the perfect "played before?" switch
  hour_of_day.png    share of US listeners' plays by hour, in UTC and in New York time
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
VARIANTS = [("hstu", "HSTU"), ("history_no_switch", "Full history,\nno switch"), ("both", "TempoRec v2\n(switch)"),
            ("oracle_ever", "Perfect switch\n(ceiling)")]


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def mean_over_seeds(summaries: list, variant: str, key: str) -> float:
    return float(np.mean([s["test"][variant][key] for s in summaries]))


def plot_switch(summaries: list, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    x = np.arange(len(VARIANTS))
    w = 0.38
    for off, key, color, label in ((-w / 2, "replay_hr@10", BLUE, "Replays (76% of listens)"),
                                   (w / 2, "new_hr@10", ORANGE, "New tracks (24%)")):
        vals = [mean_over_seeds(summaries, v, key) for v, _ in VARIANTS]
        bars = ax.bar(x + off, vals, w, color=color, edgecolor="white", linewidth=1.5, label=label)
        bars[-1].set_alpha(0.45)  # the ceiling is not a method
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    names = [f"{name}\nHR@10 {mean_over_seeds(summaries, v, 'hr@10'):.3f}" for v, name in VARIANTS]
    ax.set_xticks(x, names, fontsize=9.5, color=INK)
    ax.set_ylabel("HR@10", color=MUTED)
    seeds = f"{len(summaries)} HSTU seed{'s' if len(summaries) > 1 else ''}"
    ax.set_title(f"The switch lifts replays and new tracks together (Last.fm 1K, 62,733 test listens, {seeds})",
                 fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_ylim(0, 0.33)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_hours(local_time: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    hours = np.arange(24)
    for clock, color, label in (("utc", BLUE, "UTC (what the models see)"), ("local", ORANGE, "New York time")):
        share = 100 * np.asarray(local_time["hour_of_day"][f"us_new_york_{clock}"]["share_by_hour"])
        ax.plot(hours, share, color=color, linewidth=2, marker="o", markersize=4, label=label)
        ax.annotate(label, (23, share[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)], color=INK)
    ax.set_ylabel("share of plays (%)", color=MUTED)
    ax.set_xlim(-0.5, 27)
    ax.set_ylim(0, None)
    ax.set_title("US listeners' plays by hour: the night trough moves from 11:00 UTC to 06:00 local",
                 fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, loc="upper center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads(f.read_text()) for f in sorted(Path(args.results).glob("repeat_switch/hstu_s*/summary.json"))]
    if summaries:
        plot_switch(summaries, out / "repeat_switch.png")
    local = Path(args.results) / "local_time.json"
    if local.exists():
        plot_hours(json.loads(local.read_text()), out / "hour_of_day.png")


if __name__ == "__main__":
    main()
