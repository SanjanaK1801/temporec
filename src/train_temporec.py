"""Train TempoRec v1 (temporec.py) on Last.fm and score it like every other Last.fm model.

Builds on train_lastfm.py without changing it: the data, test targets, chunking, early stopping and result
columns are those of train_lastfm.py, and the starting point is its `temporec` (HSTU with the
artist as an item feature). The defaults match train_lastfm.py's runs (epoch cap 40, patience 10, the same
62,733 test listens), and the rows have train_lastfm.py's columns plus TempoRec's own. They go to their own file,
results/lastfm_temporec.csv, so results/lastfm.csv is never touched. The ablation ladder:

    python src/train_lastfm.py --model hstu --seed 0                        # HSTU
    python src/train_lastfm.py --model temporec --seed 0                    # + artist
    python src/train_temporec.py --time-embeddings --seed 0                 # + time embeddings
    python src/train_temporec.py --repeat-gate --seed 0                     # + repeat-or-explore gate
    python src/train_temporec.py --time-embeddings --repeat-gate --seed 0   # full TempoRec v1

Scoring goes through next_track.evaluate (temporec.score_next): RecTools' recommend(), which
train_lastfm.py uses, ranks with a plain dot product and would drop the gate's per-listener bonus.
For models without the gate both give the same top 10s (see next_track.py). Times are UTC.

--window-negatives is experimental and off in the ladder. On 10% of users for 6 epochs, 16 window
negatives with the sampling correction lowered the gate (0.06 against 0.40 without them) and HR@10
on replays (0.172 against 0.190), with no change on new tracks (0.062).
"""
import argparse
import time

import numpy as np
import pandas as pd
from lightning_fabric import seed_everything
from rectools import Columns
from rectools.dataset import Dataset

from evaluation import save_result
from lastfm_data import DATA, load_sequences, sample_test_targets
from models import build_model, chunk_histories, load_best_weights, make_trainer_func
from next_track import evaluate, model_scorer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40, help="epoch cap, as in the other Last.fm runs")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--chunk-len", type=int, default=200)
    p.add_argument("--per-user", type=int, default=100)
    p.add_argument("--sample-frac", type=float, default=1.0, help="use only this share of users (debug)")
    p.add_argument("--no-time-attention", action="store_true")
    p.add_argument("--time-embeddings", action="store_true", help="hour-of-day and day-of-week embeddings")
    p.add_argument("--repeat-gate", action="store_true", help="repeat-or-explore gate")
    p.add_argument("--gate-window", type=int, default=50, help="recent plays the gate looks at (20 on a laptop)")
    p.add_argument("--window-negatives", type=int, default=0, help="experimental, see the module docstring")
    p.add_argument("--results", default="results/lastfm_temporec.csv")
    args = p.parse_args()
    seed_everything(args.seed, workers=True)

    # Data, targets and the debug sample exactly as in train_lastfm.py.
    seq = load_sequences(args.data)
    train = pd.read_parquet(f"{args.data}/train.parquet")
    targets = sample_test_targets(seq, args.per_user, args.target_seed)
    if args.sample_frac < 1.0:
        rng = np.random.default_rng(42)
        users = np.array(sorted(train[Columns.User].unique()))
        keep = rng.choice(users, max(2, int(len(users) * args.sample_frac)), replace=False)
        train = train[train[Columns.User].isin(keep)]
        target_users = seq["users"][np.searchsorted(seq["starts"], targets, side="right") - 1]
        targets = targets[np.isin(target_users, keep)]

    feats = pd.read_parquet(f"{args.data}/item_features.parquet")
    feats = feats[feats["id"].isin(train[Columns.Item].unique())]
    train = chunk_histories(train, args.chunk_len)
    dataset = Dataset.construct(train, item_features_df=feats, cat_item_features=["artist"])

    name = "temporec" + "".join(f"+{part}" for part, on in (
        ("time", args.time_embeddings), ("gate", args.repeat_gate),
        (f"wneg{args.window_negatives}", args.window_negatives > 0)) if on)
    name += "_notime" if args.no_time_attention else ""
    run = f"lastfm_{name}_s{args.seed}"
    trainer = make_trainer_func("logs/lightning", run, args.epochs, args.patience, filter_viewed=False)
    overrides = {"session_max_len": args.chunk_len}
    if args.no_time_attention:
        overrides["relative_time_attention"] = False
    model = build_model("temporec", trainer, True, time_embeddings=args.time_embeddings,
                        repeat_gate=args.repeat_gate, gate_window=args.gate_window,
                        window_negatives=args.window_negatives, **overrides)

    start = time.time()
    model.fit(dataset)
    minutes = round((time.time() - start) / 60, 1)
    best_epoch = load_best_weights(model)
    epochs_run = model.fit_trainer.current_epoch

    # Each target is ranked from the history just before it; the request time is its timestamp.
    score_fn, to_ids, n_skip = model_scorer(model, seq["catalog"])
    res, _ = evaluate(score_fn, seq, targets, to_ids, args.chunk_len, n_skip)

    # The columns of train_lastfm.py, then TempoRec's own.
    row = {"dataset": "lastfm", "protocol": f"next_track_{args.per_user}pu", "model": name,
           "seed": args.seed, "sample_frac": args.sample_frac, "targets": len(targets),
           "max_epochs": args.epochs, "epochs_run": epochs_run, "best_epoch": best_epoch,
           "patience": args.patience, "minutes": minutes,
           "min_per_epoch": round(minutes / max(epochs_run, 1), 2),
           "hr@10": res["all_hr@10"], "ndcg@10": res["all_ndcg@10"],
           "hr@10_replay": res["replay_hr@10"], "ndcg@10_replay": res["replay_ndcg@10"],
           "hr@10_new": res["new_hr@10"], "ndcg@10_new": res["new_ndcg@10"],
           "coverage@10": res["coverage@10"],
           "max_len": args.chunk_len, "unscorable": res["unscorable"]}
    if args.repeat_gate:
        backbone = model.lightning_model.torch_model
        row.update({"gate_window": args.gate_window, "window_negatives": args.window_negatives,
                    "gate_replay": res["replay_gate"], "gate_new": res["new_gate"],
                    "gate_decay": backbone.decay.detach().item(),
                    "gate_scale": backbone.log_scale.exp().detach().item()})
    print(row)
    save_result(args.results, row)


if __name__ == "__main__":
    main()
