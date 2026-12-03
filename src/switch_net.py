"""TempoRec v2-NN: the repeat-or-explore switch as a neural network trained on the next-track loss.

repeat_switch.py fits the switch as two logistic regressions on a proxy label and grid-searches the
bonus sizes. Here the whole re-ranking is one network trained by gradient descent on what is
evaluated: full-softmax cross-entropy of the next track over the ~500K-track catalog.

For a listen, a trained HSTU gives its state h (its output at the last position, n_factors numbers)
and scores s for every track; z = s z-scored over the catalog. An MLP on [h, the 9 SWITCH_FEATURES]
gives p_window and p_ever, and

    score = z + w_win * (2 p_window - 1) * [track in the last 200 plays]
              + (2 p_ever - 1) * sum over tau of w_tau * log(1 + sum over ALL earlier plays of exp(-age / tau))

with w_win and one w_tau per decay (7, 30 and 365 days) learned. The history term is kept for each
listen's --top-k tracks with the most 365-day-decayed plays (tracks outside get a negligible bonus).
An auxiliary loss (--aux-weight) also fits p_window and p_ever to what was actually played.
--fixed-bonus <switch.json> sets w_win and w_tau to repeat_switch.py's chosen l_win, l_hist and tau
and keeps them fixed, so only the switch is learned. Learned freely, the weights keep growing:
boosting every old track lowers the loss even when it doesn't rank the right one first.

Training listens come from the validation period, which HSTU never trained on: up to
--train-per-user per listener, split by listener into a fitting set and an early-stopping set
(--stop-share). HSTU stays frozen (stage 1) unless --finetune-hstu, which also updates it at
--hstu-lr (stage 2, end to end). The best epoch by early-stopping HR@10 is scored once on the
62,733 test listens; 95% intervals resample listeners, against HSTU and, if its per_target.csv.gz
exists, against repeat_switch.py's version.

    python src/switch_net.py --checkpoint <hstu best.ckpt> --out results/switch_net/hstu_s0 --seed 0

The reported runs (results/switch_net/hstu_s*) fix the bonus sizes and weight the auxiliary loss 1,
the better of 0.1, 1 and 10 on seed 0's early-stopping listens (results/switch_net/aux_weight_s0):

    python src/switch_net.py --checkpoint <hstu best.ckpt> --seed 0 --out results/switch_net/hstu_s0 \
        --fixed-bonus results/repeat_switch/hstu_s0/switch.json --aux-weight 1 \
        --repeat-switch results/repeat_switch/hstu_s0/per_target.csv.gz \
        --train-per-user 40 --top-k 512 --batch-size 64 --epochs 10 --patience 2

Writes summary.json, epochs.csv, per_target.csv.gz and switch_net.pt to --out.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from checkpoint import write_json
from freq_recency import validation_targets
from lastfm_data import DATA, load_sequences, sample_test_targets
from load_checkpoint import load_checkpoint
from next_track import history_batches
from repeat_analysis import bootstrap_mean
from repeat_switch import SWITCH_FEATURES, TAUS, auc, switch_features

K = 10


def history_topk(seq: dict, targets: np.ndarray, to_ids: np.ndarray, taus, top_k: int):
    """Per target, over all of the listener's earlier plays: the top_k model ids by 365-day-decayed
    play count ([T, top_k], 0 = none) and log(1 + decayed count) for each tau ([T, top_k, len(taus)])."""
    items, times = seq["item"], np.asarray(seq["time"], dtype=np.float64)
    taus = np.asarray(taus, dtype=np.float64)
    ids = np.zeros((len(targets), top_k), dtype=np.int64)
    vals = np.zeros((len(targets), top_k, len(taus)), dtype=np.float32)
    user = np.searchsorted(seq["starts"], targets, side="right") - 1
    for u in np.unique(user):
        s, e = seq["starts"][u], seq["ends"][u]
        uniq, inv = np.unique(items[s:e], return_inverse=True)
        model_ids = to_ids[uniq]
        # walk the listener's targets in time order, decaying the running sums and adding the plays in between
        per_tau, pos, t_prev = np.zeros((len(uniq), len(taus))), s, None
        rows = np.flatnonzero(user == u)
        for r in rows[np.argsort(targets[rows], kind="stable")]:
            t = times[targets[r]]
            if t_prev is not None:
                per_tau *= np.exp(-(t - t_prev) / taus)
            if targets[r] > pos:
                w = np.exp(-(t - times[pos:targets[r]])[:, None] / taus)
                for j in range(len(taus)):
                    per_tau[:, j] += np.bincount(inv[pos - s:targets[r] - s], weights=w[:, j], minlength=len(uniq))
            pos, t_prev = max(pos, targets[r]), t
            keep = np.flatnonzero((per_tau[:, -1] > 0) & (model_ids > 0))
            if len(keep) > top_k:
                keep = keep[np.argpartition(-per_tau[keep, -1], top_k)[:top_k]]
            ids[r, :len(keep)] = model_ids[keep]
            vals[r, :len(keep)] = np.log1p(per_tau[keep])
    return ids, vals


class SwitchNet(nn.Module):
    """The switch MLP and the bonus weights; adds the bonuses to z-scored model scores."""

    def __init__(self, n_state: int, n_features: int, n_taus: int, hidden: int = 64, init_tau: int = 1):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_state + n_features, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.w_window = nn.Parameter(torch.tensor(1.0))
        w_hist = torch.zeros(n_taus)
        w_hist[init_tau] = 0.5  # start where the grid search landed (30-day decay, 0.5)
        self.w_hist = nn.Parameter(w_hist)

    def forward(self, state, features, z, in_window, hist_cols, hist_vals):
        """state [B, d], features [B, f], z [B, N], in_window [B, N] bool, hist_cols [B, k] (column, -1 = none),
        hist_vals [B, k, n_taus] -> (scores [B, N], switch logits [B, 2])."""
        logits = self.mlp(torch.cat([state, features], 1))
        gate = 2 * torch.sigmoid(logits) - 1
        out = z + self.w_window * gate[:, :1] * in_window
        bonus = gate[:, 1:] * (hist_vals @ self.w_hist) * (hist_cols >= 0)
        return out.scatter_add(1, hist_cols.clamp(min=0), bonus), logits


def fix_bonus(net: SwitchNet, chosen: dict) -> None:
    """Set the bonus weights to repeat_switch.py's chosen l_win, l_hist and tau (switch.json) and freeze them."""
    with torch.no_grad():
        net.w_window.fill_(chosen["l_win"])
        net.w_hist.zero_()
        net.w_hist[TAUS.index(chosen["tau_s"])] = chosen["l_hist"]
    net.w_window.requires_grad_(False)
    net.w_hist.requires_grad_(False)


def hstu_forward(backbone, x, ts, n_skip: int):
    """HSTU's state at the last position [B, d] and its scores for every track [B, N] (extra tokens dropped)."""
    embs = backbone.item_model.get_all_embeddings()
    state = backbone.encode_sessions({"x": x, "unix_ts": ts}, embs)[:, -1:, :]
    return state[:, 0, :], backbone.similarity_module(state, embs)[:, 0, n_skip:]


def standardize(scores: torch.Tensor) -> torch.Tensor:
    return (scores - scores.mean(1, keepdim=True)) / scores.std(1, unbiased=False, keepdim=True)


class Listens:
    """Everything a batch needs for a set of target listens, computed once."""

    def __init__(self, seq, targets, to_ids, max_len, top_k, mu=None, sd=None):
        self.seq, self.targets, self.to_ids, self.max_len = seq, targets, to_ids, max_len
        f, self.y_window, self.y_ever = switch_features(seq, targets, max_len)
        self.mu = f.mean(0) if mu is None else mu
        self.sd = f.std(0) + 1e-6 if sd is None else sd
        self.features = (f - self.mu) / self.sd
        self.hist_ids, self.hist_vals = history_topk(seq, targets, to_ids, TAUS, top_k)
        self.users = np.searchsorted(seq["starts"], targets, side="right") - 1
        self.replay = seq["replay"][targets]

    def batch(self, idx, n_skip, device):
        x, ts, true, _ = next(history_batches(self.seq, self.targets[idx], self.to_ids, self.max_len, len(idx)))
        x = torch.as_tensor(x, device=device)
        hist_ids = torch.as_tensor(self.hist_ids[idx], device=device)
        return {"x": x, "ts": torch.as_tensor(ts, device=device),
                "true": torch.as_tensor(true, device=device) - n_skip,  # column; negative if unknown
                "features": torch.as_tensor(self.features[idx], device=device),
                "hist_cols": torch.where(hist_ids > 0, hist_ids - n_skip, -1),
                "hist_vals": torch.as_tensor(self.hist_vals[idx], device=device),
                "labels": torch.as_tensor(np.stack([self.y_window[idx], self.y_ever[idx]], 1), device=device)}


def score_batch(backbone, net, b, n_skip, grad_hstu=False):
    """(scores [B, N], switch logits or None); net None = plain HSTU."""
    with torch.set_grad_enabled(grad_hstu):
        state, s = hstu_forward(backbone, b["x"], b["ts"], n_skip)
        z = standardize(s.float())
    if net is None:
        return z, None
    in_window = torch.zeros_like(z, dtype=torch.bool)
    r, c = torch.nonzero(b["x"] >= n_skip, as_tuple=True)
    in_window[r, b["x"][r, c] - n_skip] = True
    return net(state.float(), b["features"], z, in_window, b["hist_cols"], b["hist_vals"])


@torch.no_grad()
def hits(backbone, net, listens, n_skip, device, batch_size):
    """Hit at K per target listen (an unknown next track is a miss)."""
    out = []
    for lo in range(0, len(listens.targets), batch_size):
        b = listens.batch(np.arange(lo, min(lo + batch_size, len(listens.targets))), n_skip, device)
        scores, _ = score_batch(backbone, net, b, n_skip)
        known = b["true"] >= 0
        true_score = scores.gather(1, b["true"].clamp(min=0)[:, None])
        out.append((((scores > true_score).sum(1) + 1 <= K) & known).cpu().numpy())
    return np.concatenate(out).astype(float)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA)
    p.add_argument("--checkpoint", required=True, help="HSTU best.ckpt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--per-user", type=int, default=100)
    p.add_argument("--train-per-user", type=int, default=200)
    p.add_argument("--stop-share", type=float, default=0.15, help="share of listeners for early stopping")
    p.add_argument("--top-k", type=int, default=1024)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--aux-weight", type=float, default=0.1)
    p.add_argument("--fixed-bonus", default=None, help="repeat_switch.py switch.json whose bonus sizes to keep fixed")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--finetune-hstu", action="store_true")
    p.add_argument("--hstu-lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--sample-users", type=int, default=0, help="debug: only this many listeners")
    p.add_argument("--repeat-switch", default=None, help="repeat_switch.py per_target.csv.gz to compare with")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/switch_net/hstu_s0")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    seq = load_sequences(args.data)
    model = load_checkpoint(args.checkpoint, args.device)
    backbone = model.lightning_model.torch_model.eval()
    for prm in backbone.parameters():
        prm.requires_grad_(args.finetune_hstu)
    prep = model.data_preparator
    to_ids = pd.Series(seq["catalog"]).map(prep.item_id_map.to_internal).fillna(0).astype(np.int64).to_numpy()
    n_skip = prep.n_item_extra_tokens

    train, test = validation_targets(seq, args.train_per_user, args.seed), sample_test_targets(seq, args.per_user, 0)
    if args.sample_users:
        keep_users = np.arange(len(seq["starts"]))[:args.sample_users]
        in_sample = lambda t: np.isin(np.searchsorted(seq["starts"], t, side="right") - 1, keep_users)
        train, test = train[in_sample(train)], test[in_sample(test)]
    train_users = np.unique(np.searchsorted(seq["starts"], train, side="right") - 1)
    stop_users = rng.choice(train_users, max(1, int(len(train_users) * args.stop_share)), replace=False)
    is_stop = np.isin(np.searchsorted(seq["starts"], train, side="right") - 1, stop_users)
    fit = Listens(seq, train[~is_stop], to_ids, args.max_len, args.top_k)
    stop = Listens(seq, train[is_stop], to_ids, args.max_len, args.top_k, fit.mu, fit.sd)
    test_l = Listens(seq, test, to_ids, args.max_len, args.top_k, fit.mu, fit.sd)
    print(f"listens: fit {len(fit.targets):,}, early stopping {len(stop.targets):,}, test {len(test):,}; "
          f"prepared in {time.time() - t0:.0f}s", flush=True)

    net = SwitchNet(backbone.item_model.get_all_embeddings().shape[1], len(SWITCH_FEATURES), len(TAUS),
                    args.hidden).to(args.device)
    if args.fixed_bonus:
        fix_bonus(net, json.load(open(args.fixed_bonus)))
    groups = [{"params": [q for q in net.parameters() if q.requires_grad], "lr": args.lr}]
    if args.finetune_hstu:
        groups.append({"params": backbone.parameters(), "lr": args.hstu_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base_stop = hits(backbone, None, stop, n_skip, args.device, args.batch_size).mean()
    print(f"early-stopping HR@10, HSTU alone: {base_stop:.4f}", flush=True)

    best, best_state, bad, log = -1.0, None, 0, []
    for epoch in range(args.epochs):
        t1, losses = time.time(), []
        net.train()
        for idx in np.array_split(rng.permutation(len(fit.targets)), max(1, len(fit.targets) // args.batch_size)):
            b = fit.batch(idx, n_skip, args.device)
            known = b["true"] >= 0
            if not known.any():
                continue
            scores, logits = score_batch(backbone, net, b, n_skip, grad_hstu=args.finetune_hstu)
            loss = nn.functional.cross_entropy(scores[known], b["true"][known])
            loss = loss + args.aux_weight * nn.functional.binary_cross_entropy_with_logits(logits, b["labels"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        net.eval()
        hr = hits(backbone, net, stop, n_skip, args.device, args.batch_size).mean()
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "stop_hr@10": float(hr),
                    "w_window": net.w_window.item(), **{f"w_hist_{int(t // 86400)}d": float(w) for t, w in
                                                        zip(TAUS, net.w_hist.tolist())},
                    "minutes": (time.time() - t1) / 60})
        print(log[-1], flush=True)
        if hr > best:
            best, bad = hr, 0
            best_state = ({k: v.detach().clone() for k, v in net.state_dict().items()},
                          {k: v.detach().clone() for k, v in backbone.state_dict().items()} if args.finetune_hstu else None)
        else:
            bad += 1
            if bad >= args.patience:
                break
    pd.DataFrame(log).to_csv(out / "epochs.csv", index=False)
    net.load_state_dict(best_state[0])
    torch.save({"net": best_state[0], "mu": fit.mu, "sd": fit.sd, "args": vars(args)}, out / "switch_net.pt")

    hit_net = hits(backbone, net, test_l, n_skip, args.device, args.batch_size)
    rep = test_l.replay
    with torch.no_grad():
        p_test = []
        for lo in range(0, len(test), args.batch_size):
            b = test_l.batch(np.arange(lo, min(lo + args.batch_size, len(test))), n_skip, args.device)
            state, _ = hstu_forward(backbone, b["x"], b["ts"], n_skip)
            p_test.append(torch.sigmoid(net.mlp(torch.cat([state.float(), b["features"]], 1))).cpu().numpy())
    p_test = np.concatenate(p_test)
    if args.finetune_hstu:  # plain HSTU from the original weights
        model = load_checkpoint(args.checkpoint, args.device)
        backbone = model.lightning_model.torch_model.eval()
    hit_hstu = hits(backbone, None, test_l, n_skip, args.device, args.batch_size)
    per = pd.DataFrame({"user": test_l.users, "replay": test_l.replay, "hstu": hit_hstu.astype(np.int8),
                        "switch_net": hit_net.astype(np.int8)})
    per.to_csv(out / "per_target.csv.gz", index=False)
    summary = {"listens": {"fit": len(fit.targets), "early_stopping": len(stop.targets), "test": len(test)},
               "best_stop_hr@10": best, "stop_hr@10_hstu": float(base_stop), "epochs_run": len(log),
               "finetune_hstu": args.finetune_hstu, "fixed_bonus": args.fixed_bonus, "aux_weight": args.aux_weight,
               "test_auc": {"p_window": auc(p_test[:, 0], test_l.y_window), "p_ever": auc(p_test[:, 1], test_l.y_ever)},
               "test": {}}
    for name, h in (("hstu", hit_hstu), ("switch_net", hit_net)):
        summary["test"][name] = {"hr@10": float(h.mean()), "replay_hr@10": float(h[rep].mean()),
                                 "new_hr@10": float(h[~rep].mean())}
    est, lo, hi = bootstrap_mean(hit_net - hit_hstu, test_l.users)
    summary["test"]["switch_net"]["minus_hstu"] = {"diff": est, "ci95": [lo, hi]}
    rs = Path(args.repeat_switch) if args.repeat_switch else None
    if rs and rs.exists():
        other = pd.read_csv(rs)["both"].to_numpy(float)
        if len(other) == len(hit_net):
            est, lo, hi = bootstrap_mean(hit_net - other, test_l.users)
            summary["test"]["switch_net"]["minus_repeat_switch"] = {"diff": est, "ci95": [lo, hi]}
    summary["minutes"] = (time.time() - t0) / 60
    write_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
