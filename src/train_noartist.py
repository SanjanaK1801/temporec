"""TempoRec v1's components on plain HSTU, without the artist feature (ablation).

The seed-0 ladder (results/lastfm_temporec.csv) builds every TempoRec v1 rung on train_lastfm.py's `temporec`,
which adds the artist feature, and the artist feature alone costs 0.018 HR@10. This script trains
the time embeddings and the repeat-or-explore gate on plain HSTU instead, so each component is
measured against HSTU directly:

    python src/train_noartist.py --seed 0 --time-embeddings --results results/lastfm_noartist_time.csv
    python src/train_noartist.py --seed 0 --repeat-gate --results results/lastfm_noartist_gate.csv

Same data, test listens, epoch cap, patience, scoring and result columns as src/train_temporec.py.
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

p = argparse.ArgumentParser()
p.add_argument("--data", default=DATA)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--patience", type=int, default=10)
p.add_argument("--chunk-len", type=int, default=200)
p.add_argument("--sample-frac", type=float, default=1.0)
p.add_argument("--time-embeddings", action="store_true")
p.add_argument("--repeat-gate", action="store_true")
p.add_argument("--gate-window", type=int, default=50)
p.add_argument("--results", default="results/lastfm_noartist.csv")
args = p.parse_args()
seed_everything(args.seed, workers=True)

seq = load_sequences(args.data)
train = pd.read_parquet(f"{args.data}/train.parquet")
targets = sample_test_targets(seq, 100, 0)
if args.sample_frac < 1.0:
    keep = np.random.default_rng(42).choice(np.array(sorted(train[Columns.User].unique())),
                                            max(2, int(train[Columns.User].nunique() * args.sample_frac)), replace=False)
    train = train[train[Columns.User].isin(keep)]
    targets = targets[np.isin(seq["users"][np.searchsorted(seq["starts"], targets, side="right") - 1], keep)]
dataset = Dataset.construct(chunk_histories(train, args.chunk_len))

name = "hstu" + "".join(f"+{n}" for n, on in (("time", args.time_embeddings), ("gate", args.repeat_gate)) if on)
trainer = make_trainer_func("logs/lightning", f"lastfm_{name}_s{args.seed}", args.epochs, args.patience,
                            filter_viewed=False)
model = build_model("hstu", trainer, False, time_embeddings=args.time_embeddings, repeat_gate=args.repeat_gate,
                    gate_window=args.gate_window, session_max_len=args.chunk_len)
start = time.time()
model.fit(dataset)
minutes = round((time.time() - start) / 60, 1)
best_epoch = load_best_weights(model)
epochs_run = model.fit_trainer.current_epoch
score_fn, to_ids, n_skip = model_scorer(model, seq["catalog"])
res, _ = evaluate(score_fn, seq, targets, to_ids, args.chunk_len, n_skip)

row = {"dataset": "lastfm", "protocol": "next_track_100pu", "model": name, "seed": args.seed,
       "sample_frac": args.sample_frac, "targets": len(targets), "max_epochs": args.epochs, "epochs_run": epochs_run,
       "best_epoch": best_epoch, "patience": args.patience, "minutes": minutes,
       "min_per_epoch": round(minutes / max(epochs_run, 1), 2),
       "hr@10": res["all_hr@10"], "ndcg@10": res["all_ndcg@10"],
       "hr@10_replay": res["replay_hr@10"], "ndcg@10_replay": res["replay_ndcg@10"],
       "hr@10_new": res["new_hr@10"], "ndcg@10_new": res["new_ndcg@10"],
       "coverage@10": res["coverage@10"], "max_len": args.chunk_len, "unscorable": res["unscorable"]}
if args.repeat_gate:
    bb = model.lightning_model.torch_model
    row.update({"gate_window": args.gate_window, "window_negatives": 0, "gate_replay": res["replay_gate"],
                "gate_new": res["new_gate"], "gate_decay": bb.decay.detach().item(),
                "gate_scale": bb.log_scale.exp().detach().item()})
print(row)
save_result(args.results, row)
