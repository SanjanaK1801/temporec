"""Who gains from TempoRec v1's repeat-or-explore gate? Accuracy and the gate by how much people replay.

Scores the same 62,733 Last.fm test listens with four methods, all from the last 200 plays before
each listen: recently played (next_track_baselines.recent_topk), frequency + recency (freq_recency.py, its
validation-chosen settings), HSTU and TempoRec v1 (next_track.evaluate; the models are loaded from
their training checkpoints).

A listener's replay rate is the share of their plays before the test period (train + validation)
that were replays, so it uses no test information. Listeners are cut into 5 equal-size groups by
it. Per group: HR@10 of each method, the average gate, and 95% intervals for TempoRec - HSTU and
HSTU - frequency + recency from 2,000 bootstrap resamples of listeners (a listener's listens stay
together). Also: the correlation, across listeners, of their average gate with their replay rate.

    python src/repeat_analysis.py --hstu <hstu best.ckpt> --temporec <temporec best.ckpt>

Writes per_target.csv.gz, by_replay_group.csv, gate_by_listener.csv and summary.json to --out.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from checkpoint import write_json
from freq_recency import freq_recency_scorer
from lastfm_data import DATA, SPLIT_CODE, load_sequences, sample_test_targets
from load_checkpoint import load_checkpoint
from next_track import catalog_ids, evaluate, model_scorer, summarize
from next_track_baselines import recent_topk

K = 10


def user_replay_rates(seq: dict) -> np.ndarray:
    """Per listener: share of their train + validation plays that were replays (nan if none)."""
    before = seq["split"] < SPLIT_CODE["test"]
    user = np.repeat(np.arange(len(seq["starts"])), seq["ends"] - seq["starts"])
    plays = np.bincount(user[before], minlength=len(seq["starts"]))
    replays = np.bincount(user[before], weights=seq["replay"][before], minlength=len(seq["starts"]))
    return np.divide(replays, plays, out=np.full(len(plays), np.nan), where=plays > 0)


def recently_played_ranks(seq: dict, targets: np.ndarray, max_len: int) -> np.ndarray:
    """Rank of each target in its listener's 10 most recent distinct tracks (inf if not there).

    Ranks only the top 10, since recently played recommends nothing else: a scorer giving every
    unplayed track the same score would let one share rank n_played + 1 and count as a hit."""
    starts = seq["starts"][np.searchsorted(seq["starts"], targets, side="right") - 1]
    ranks = np.full(len(targets), np.inf)
    for j, (s, p) in enumerate(zip(starts, targets)):
        top = recent_topk(seq["item"], int(s), int(p), K, max_back=max_len)
        if seq["item"][p] in top:
            ranks[j] = top.index(seq["item"][p]) + 1
    return ranks


def bootstrap_mean(values: np.ndarray, users: np.ndarray, n: int = 2000, seed: int = 0):
    """Mean of `values` and its 95% interval, resampling whole listeners."""
    df = pd.DataFrame({"v": values, "u": users}).groupby("u")["v"].agg(["sum", "size"])
    s, c = df["sum"].to_numpy(), df["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(df), (n, len(df)))
    boot = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(s.sum() / c.sum()), float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA)
    p.add_argument("--hstu", required=True, help="HSTU best.ckpt")
    p.add_argument("--temporec", required=True, help="TempoRec best.ckpt")
    p.add_argument("--freq-recency", default="results/lastfm_freq_recency.json")
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--per-user", type=int, default=100)
    p.add_argument("--groups", type=int, default=5)
    p.add_argument("--out", default="results/repeat_analysis")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seq = load_sequences(args.data)
    targets = sample_test_targets(seq, args.per_user, 0)
    user = np.searchsorted(seq["starts"], targets, side="right") - 1
    rate = user_replay_rates(seq)
    fr = json.loads(Path(args.freq_recency).read_text())["test"]
    counts = np.bincount(seq["item"][seq["split"] == SPLIT_CODE["train"]], minlength=seq["n_items"])
    ids = catalog_ids(seq["n_items"])
    methods = {"freq_recency": (freq_recency_scorer(counts, fr["tau_s"], fr["floor"]), ids, 1),
               "hstu": model_scorer(load_checkpoint(args.hstu), seq["catalog"], "cpu"),
               "temporec": model_scorer(load_checkpoint(args.temporec), seq["catalog"], "cpu")}

    per = pd.DataFrame({"user": user, "replay": seq["replay"][targets], "user_replay_rate": rate[user]})
    per["rank_recently_played"] = recently_played_ranks(seq, targets, args.max_len)
    res = summarize(pd.DataFrame({"rank": per["rank_recently_played"], "replay": per["replay"], "gate": np.nan}), K)
    overall = {"recently_played": {k: res[k] for k in ("all_hr@10", "replay_hr@10", "new_hr@10")}}
    print("recently_played", overall["recently_played"], flush=True)
    for name, (score_fn, to_ids, n_skip) in methods.items():
        res, pt = evaluate(score_fn, seq, targets, to_ids, args.max_len, n_skip)
        per[f"rank_{name}"] = pt["rank"].to_numpy()
        if pt["gate"].notna().any():
            per["gate"] = pt["gate"].to_numpy()
        overall[name] = {k: res[k] for k in ("all_hr@10", "replay_hr@10", "new_hr@10", "unscorable")}
        print(name, overall[name], flush=True)
    per.to_csv(out / "per_target.csv.gz", index=False)

    names = ["recently_played", *methods]
    hit = {name: (per[f"rank_{name}"] <= K).to_numpy(float) for name in names}
    listeners = per.groupby("user")["user_replay_rate"].first()
    edges = listeners.quantile(np.linspace(0, 1, args.groups + 1)).to_numpy()
    per["group"] = pd.cut(per["user_replay_rate"], edges, include_lowest=True,
                          labels=[f"Q{i}" for i in range(1, args.groups + 1)])
    rows = []
    for group, sub in [(g, per[per["group"] == g]) for g in per["group"].cat.categories] + [("all", per)]:
        idx, u = sub.index.to_numpy(), sub["user"].to_numpy()
        row = {"group": group, "listeners": sub["user"].nunique(), "targets": len(sub),
               "replay_rate": sub["user_replay_rate"].mean(), "target_replay_share": sub["replay"].mean(),
               "gate": sub["gate"].mean()}
        row.update({f"hr@10_{name}": hit[name][idx].mean() for name in names})
        for label, a, b in (("temporec_minus_hstu", "temporec", "hstu"), ("hstu_minus_freq_recency", "hstu", "freq_recency")):
            est, lo, hi = bootstrap_mean(hit[a][idx] - hit[b][idx], u)
            row.update({label: est, f"{label}_lo": lo, f"{label}_hi": hi})
        rows.append(row)
    by_group = pd.DataFrame(rows)
    by_group.to_csv(out / "by_replay_group.csv", index=False, float_format="%.6f")

    gate_by_listener = per.groupby("user").agg(replay_rate=("user_replay_rate", "first"), gate=("gate", "mean"),
                                               targets=("gate", "size"))
    gate_by_listener.to_csv(out / "gate_by_listener.csv", float_format="%.6f")
    summary = {
        "targets": len(targets), "overall": overall, "group_edges": edges.tolist(),
        "freq_recency": {"tau_s": fr["tau_s"], "floor": fr["floor"]},
        "gate_vs_replay_rate": {"pearson": float(gate_by_listener["replay_rate"].corr(gate_by_listener["gate"])),
                                "spearman": float(gate_by_listener["replay_rate"].corr(gate_by_listener["gate"],
                                                                                       method="spearman"))},
        "gate_before": {"replays": float(per.loc[per["replay"], "gate"].mean()),
                        "new": float(per.loc[~per["replay"], "gate"].mean())},
    }
    write_json(summary, out / "summary.json")
    pd.set_option("display.width", 220)
    print(by_group.round(4).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("gate_vs_replay_rate", "gate_before")}, indent=1))


if __name__ == "__main__":
    main()
