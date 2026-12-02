"""Frequency-and-recency baseline for Last.fm next-track prediction (TR-10).

A stronger repeat baseline than "recently played": every track in the listener's last 200 plays
gets, for each of its plays,

    floor + exp(-(request time - play time) / tau)

so tracks played often and recently score highest. floor = 0 ranks by recency-weighted plays
alone; a large floor ranks mostly by play count. A popularity term too small to change any other
order breaks ties among tracks the listener never played. tau and floor are chosen on validation
listens (up to 20 per user), then the best pair is scored once on the same 62,733 test listens as
the models, through next_track.evaluate with the same 200-play histories.

    python src/freq_recency.py
"""
import argparse
import itertools
import json

import numpy as np
import torch

from checkpoint import write_json
from lastfm_data import DATA, SPLIT_CODE, load_sequences, sample_test_targets
from next_track import catalog_ids, evaluate

TAUS = [600, 3600, 6 * 3600, 86400, 7 * 86400, 30 * 86400]  # seconds
FLOORS = [0.0, 0.01, 0.1, 1.0]


def freq_recency_scorer(train_counts: np.ndarray, tau: float, floor: float):
    """score_fn for next_track.evaluate; ids are catalog positions + 1 (next_track.catalog_ids)."""
    tiebreak = torch.zeros(len(train_counts) + 1)
    tiebreak[1:] = torch.as_tensor(train_counts / max(train_counts.max(), 1) * 1e-6, dtype=torch.float32)

    def score_fn(x, ts):
        x = torch.as_tensor(x)
        ts = torch.as_tensor(ts, dtype=torch.float64)
        age = (ts[:, -1:] - ts[:, :-1]).clamp(min=0)
        weight = (floor + torch.exp(-age / tau)).float() * (x > 0)
        scores = tiebreak.expand(len(x), -1).clone()
        scores.scatter_add_(1, x, weight)
        return scores, None

    return score_fn


def validation_targets(seq: dict, per_user: int = 20, seed: int = 0) -> np.ndarray:
    """Up to `per_user` validation listens per user (seeded), as sample_test_targets does for test."""
    rng = np.random.default_rng(seed)
    out = []
    for s, e in zip(seq["starts"], seq["ends"]):
        pos = s + np.flatnonzero(seq["split"][s:e] == SPLIT_CODE["val"])
        pos = pos[pos > s]
        if len(pos) > per_user:
            pos = np.sort(rng.choice(pos, per_user, replace=False))
        out.append(pos)
    return np.concatenate(out) if out else np.array([], dtype=int)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA)
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--per-user", type=int, default=100)
    p.add_argument("--val-per-user", type=int, default=20)
    p.add_argument("--out", default="results/lastfm_freq_recency.json")
    args = p.parse_args()

    seq = load_sequences(args.data)
    counts = np.bincount(seq["item"][seq["split"] == SPLIT_CODE["train"]], minlength=seq["n_items"])
    to_ids = catalog_ids(seq["n_items"])
    val = validation_targets(seq, args.val_per_user)
    print(f"validation listens: {len(val):,}", flush=True)
    grid = []
    for tau, floor in itertools.product(TAUS, FLOORS):
        res, _ = evaluate(freq_recency_scorer(counts, tau, floor), seq, val, to_ids, args.max_len, batch_size=256)
        grid.append({"tau_s": tau, "floor": floor, "val_hr@10": res["all_hr@10"]})
        print(grid[-1], flush=True)
    best = max(grid, key=lambda r: r["val_hr@10"])

    test = sample_test_targets(seq, args.per_user, 0)
    res, _ = evaluate(freq_recency_scorer(counts, best["tau_s"], best["floor"]), seq, test, to_ids, args.max_len,
                      batch_size=256)
    out = {"model": "freq_recency", "tau_s": best["tau_s"], "floor": best["floor"], "targets": len(test), **res}
    print(json.dumps(out, indent=1))
    write_json({"test": out, "grid": grid}, args.out)


if __name__ == "__main__":
    main()
