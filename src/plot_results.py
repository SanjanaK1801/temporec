"""Evaluation figures for the report, drawn from the files in results/ (nothing is retrained).

    python src/plot_results.py

Writes to figures/:
  lastfm_models.png      HR@10 on replays and on new tracks for every Last.fm baseline and model
                         (models trained with several seeds: the mean)
  lastfm_seeds.png       test HR@10 of each training seed, with the mean
  temporec_v2_gains.png  HR@10 gain over HSTU on each HSTU seed, with 95% listener-bootstrap intervals:
                         TempoRec v2, its switch alone, and the neural switch
  movielens.png          our MovieLens-1M HR@10 (mean and standard deviation over seeds) next to the HSTU
                         paper's and RecTools' published numbers
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from make_tables import PUBLISHED  # noqa: E402
from plot_repeat import BLUE, GRID, INK, MUTED, ORANGE, style  # noqa: E402

LIGHT = "#b9b7b0"


def summaries(results: Path, pattern: str) -> list:
    return [json.loads(f.read_text()) for f in sorted(results.glob(pattern))]


def csv_runs(results: Path, file: str, model: str) -> pd.DataFrame:
    df = pd.read_csv(results / file)
    return df[df["model"] == model]


def lastfm_rows(results: Path) -> list:
    """(name, HR@10, replays, new, per-seed HR@10) for every Last.fm method, weakest first."""
    base = json.loads((results / "next_track_baselines.json").read_text())
    fr = json.loads((results / "lastfm_freq_recency.json").read_text())["test"]
    rows = [("Most popular", base["most_popular"]["all"]["HR@10"], base["most_popular"]["replay"]["HR@10"],
             base["most_popular"]["new"]["HR@10"], []),
            ("Recently played", base["recently_played"]["all"]["HR@10"], base["recently_played"]["replay"]["HR@10"],
             base["recently_played"]["new"]["HR@10"], []),
            ("Frequency + recency", fr["all_hr@10"], fr["replay_hr@10"], fr["new_hr@10"], [])]
    for file, key, name in [("lastfm.csv", "sasrec", "SASRec"), ("lastfm_temporec.csv", "temporec+time+gate", "TempoRec v1"),
                            ("lastfm.csv", "hstu_notime", "HSTU, no time attention"), ("lastfm.csv", "hstu", "HSTU")]:
        runs = csv_runs(results, file, key)
        rows.append((name, runs["hr@10"].mean(), runs["hr@10_replay"].mean(), runs["hr@10_new"].mean(),
                     runs["hr@10"].tolist()))
    for pattern, part, name in [("switch_net/hstu_s*/summary.json", "switch_net", "Neural switch"),
                                ("repeat_switch/hstu_s*/summary.json", "both", "TempoRec v2")]:
        runs = [s["test"][part] for s in summaries(results, pattern)]
        if runs:
            rows.append((name, np.mean([r["hr@10"] for r in runs]), np.mean([r["replay_hr@10"] for r in runs]),
                         np.mean([r["new_hr@10"] for r in runs]), [r["hr@10"] for r in runs]))
    return rows


def plot_models(rows: list, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
    y = np.arange(len(rows))
    h = 0.38
    for off, i, color, label in ((h / 2, 2, BLUE, "Replays (76% of test listens)"), (-h / 2, 3, ORANGE, "New tracks (24%)")):
        vals = [r[i] for r in rows]
        ax.barh(y + off, vals, h, color=color, edgecolor="white", linewidth=1, label=label)
        for yy, v in zip(y + off, vals):
            ax.text(v + 0.003, yy, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [f"{r[0]}  ·  HR@10 {r[1]:.3f}" for r in rows], fontsize=9, color=INK)
    ax.set_xlabel("HR@10", color=MUTED)
    ax.set_xlim(0, 0.31)
    ax.set_title("Last.fm 1K next-track test (62,733 listens): replays and new tracks", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_seeds(rows: list, out: Path) -> None:
    seeded = [r for r in rows if len(r[4]) > 1]
    recent = next(r[1] for r in rows if r[0] == "Recently played")
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    for i, (name, mean, _, _, per_seed) in enumerate(seeded):
        ax.scatter(per_seed, [i] * len(per_seed), s=40, color=BLUE, zorder=3)
        ax.plot([mean, mean], [i - 0.25, i + 0.25], color=INK, linewidth=2.5, zorder=4)
        ax.text(max(per_seed) + 0.002, i, f"mean {mean:.4f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(recent, color=MUTED, linestyle="--", linewidth=1)
    ax.text(recent + 0.001, -0.45, f"Recently played {recent:.3f}", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(seeded)), [r[0] for r in seeded], fontsize=9, color=INK)
    ax.set_xlabel("test HR@10 (each dot is one training seed; TempoRec v2 and the neural switch: one HSTU seed)",
                  color=MUTED, fontsize=9)
    ax.set_xlim(recent - 0.005, 0.255)
    ax.set_title("Every seed lands in the same order", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_gains(results: Path, out: Path) -> None:
    v2 = {Path(f).parent.name: json.loads(f.read_text()) for f in sorted(results.glob("repeat_switch/hstu_s*/summary.json"))}
    nets = {Path(f).parent.name: json.loads(f.read_text()) for f in sorted(results.glob("switch_net/hstu_s*/summary.json"))}
    series = [("TempoRec v2 − HSTU", BLUE, lambda s: v2[s]["test"]["both"]["minus_hstu"]),
              ("its switch alone (v2 − the same bonuses always on)", LIGHT, lambda s: v2[s]["switch_minus_no_switch"]["both"]),
              ("neural switch − HSTU", ORANGE, lambda s: nets[s]["test"]["switch_net"]["minus_hstu"] if s in nets else None)]
    seeds = sorted(v2)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    for j, (label, color, get) in enumerate(series):
        for i, seed in enumerate(seeds):
            d = get(seed)
            if d is None:
                continue
            yy = i + (j - 1) * 0.22
            ax.plot(d["ci95"], [yy, yy], color=color, linewidth=3, solid_capstyle="round")
            ax.scatter([d["diff"]], [yy], s=45, color=color, edgecolor=INK, linewidth=0.6, zorder=3,
                       label=label if i == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(seeds)), [f"HSTU seed {s[-1]}" for s in seeds], fontsize=9, color=INK)
    ax.set_xlabel("HR@10 difference on the 62,733 test listens (95% interval over listeners)", color=MUTED, fontsize=9)
    ax.set_title("TempoRec v2 beats HSTU on every seed, and its switch adds to that", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_movielens(results: Path, out: Path) -> None:
    df = pd.read_csv(results / "movielens.csv")
    models = [("sasrec", "SASRec"), ("bert4rec", "BERT4Rec"), ("hstu", "HSTU"), ("hstu_large", "HSTU-large"),
              ("hstu_notime", "HSTU, no time\nattention"), ("temporec", "HSTU + genre")]
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    x = np.arange(len(models))
    w = 0.27
    ours = [df[df["model"] == m]["hr@10"] for m, _ in models]
    xo = np.array([xx - w if m in PUBLISHED else xx for xx, (m, _) in zip(x, models)])  # alone: centred on its label
    ax.bar(xo, [o.mean() for o in ours], w, yerr=[o.std() for o in ours], color=BLUE, edgecolor="white",
           error_kw={"ecolor": INK, "capsize": 3, "linewidth": 1}, label="Ours (mean ± std, 3 seeds)")
    for k, (off, color, label) in enumerate(((0, LIGHT, "HSTU paper"), (w, MUTED, "RecTools"))):
        vals = [float(PUBLISHED[m][k].split(" / ")[0]) if m in PUBLISHED else np.nan for m, _ in models]
        ax.bar(x + off, vals, w, color=color, edgecolor="white", label=label)
    for xx, o in zip(xo, ours):
        ax.text(xx, o.mean() + o.std() + 0.006, f"{o.mean():.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [n for _, n in models], fontsize=9, color=INK)
    ax.set_ylabel("HR@10", color=MUTED)
    ax.set_ylim(0, 0.42)
    ax.set_title("MovieLens-1M: our training reproduces the published numbers", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = lastfm_rows(results)
    plot_models(rows, out / "lastfm_models.png")
    plot_seeds(rows, out / "lastfm_seeds.png")
    plot_gains(results, out / "temporec_v2_gains.png")
    plot_movielens(results, out / "movielens.png")


if __name__ == "__main__":
    main()
