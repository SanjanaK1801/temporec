"""TempoRec v2: a learned repeat-or-explore switch on top of a trained HSTU, using the listener's full history.

HSTU sees only the last 200 plays, yet on the Last.fm test listens about 32% of next plays are in
those 200 and about 76% are tracks the listener has played at some point. This re-ranks HSTU's
scores for each listen (z-scored per listen) with two bonuses:

    window:  l_win  * (2 p_window - 1) * [track is in the last 200 plays]
    history: l_hist * (2 p_ever   - 1) * log(1 + sum over ALL earlier plays of the track of exp(-age / tau))

p_window = P(next play is in the last 200 plays) and p_ever = P(next play is a track played
before), each a logistic regression on 9 history features (SWITCH_FEATURES), fitted on
validation listens (up to 20 per user). A probability below 0.5 turns a bonus into a penalty, so
the switch can push old tracks down when the listener is about to explore. "No switch" variants
fix both probabilities at 1 (the same bonuses, always on), to separate the switch from the extra
history. l_win, l_hist and tau are chosen on validation for each variant; the chosen settings are
scored once on the same 62,733 test listens as the models, with 95% intervals from 2,000
bootstrap resamples of listeners. Ceilings: oracle switches that know whether the next play is in
the window / was ever played, and rank only the matching tracks.

    python src/repeat_switch.py --checkpoint <hstu best.ckpt>

Writes summary.json, per_target.csv.gz (hit or miss at 10 per variant) and switch.json (the fitted
switch and the chosen "both" settings, which the demo uses) to --out.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from checkpoint import write_json
from freq_recency import validation_targets
from lastfm_data import DATA, load_sequences, sample_test_targets
from load_checkpoint import load_checkpoint
from next_track import history_batches, model_scorer
from repeat_analysis import bootstrap_mean

K = 10
DAY = 86400.0
TAUS = [7 * DAY, 30 * DAY, 365 * DAY]
L_WIN = [0, 0.5, 1, 2]
L_HIST = [0, 0.25, 0.5, 1, 2]
SWITCH_FEATURES = ["replay_last_1", "replay_last_5", "replay_last_20", "replay_window", "replay_all",
                   "log_minutes_since_last_play", "log_hours_over_last_20", "distinct_share_last_50",
                   "log_history_length"]


def user_starts(seq: dict, targets: np.ndarray) -> np.ndarray:
    return seq["starts"][np.searchsorted(seq["starts"], targets, side="right") - 1]


def history_features(items, times, replay, s: int, p: int, max_len: int) -> list:
    """SWITCH_FEATURES of a request at position p of a listener whose plays start at s (times[p] = request time)."""
    lo = max(s, p - max_len)
    win, r = items[lo:p], replay[lo:p]
    return [r[-1:].mean(), r[-5:].mean(), r[-20:].mean(), r.mean(), replay[s:p].mean(),
            np.log1p((times[p] - times[p - 1]) / 60), np.log1p((times[p] - times[max(s, p - 20)]) / 3600),
            len(set(win[-50:].tolist())) / min(50, len(win)), np.log(p - s)]


def switch_features(seq: dict, targets: np.ndarray, max_len: int):
    """SWITCH_FEATURES for each target, and its labels: in the last max_len plays, played ever before."""
    items, times, replay = seq["item"], seq["time"], seq["replay"]
    f, y_window, y_ever = [], [], []
    for s, p in zip(user_starts(seq, targets), targets):
        y_window.append(items[p] in set(items[max(s, p - max_len):p].tolist()))
        y_ever.append(replay[p])
        f.append(history_features(items, times, replay, s, p, max_len))
    return np.asarray(f, np.float32), np.asarray(y_window, np.float32), np.asarray(y_ever, np.float32)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, max_iter: int = 300):
    """Logistic regression (L-BFGS, small L2 penalty); returns its weights and bias as lists."""
    X, y = torch.tensor(X), torch.tensor(y)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().tolist(), b.detach().tolist()


def logistic(Z: np.ndarray, w, b) -> np.ndarray:
    return torch.sigmoid(torch.tensor(Z) @ torch.tensor(w) + torch.tensor(b)).numpy()


def fit_switch(f: np.ndarray, y_window: np.ndarray, y_ever: np.ndarray) -> dict:
    """Standardize the features, then fit p_window and p_ever."""
    mu, sd = f.mean(0), f.std(0) + 1e-6
    z = (f - mu) / sd
    return {"features": SWITCH_FEATURES, "mean": mu.tolist(), "std": sd.tolist(),
            "p_window": fit_logistic(z, y_window), "p_ever": fit_logistic(z, y_ever)}


def switch_probs(switch: dict, f: np.ndarray):
    """(p_window, p_ever) for feature rows f."""
    z = ((f - np.asarray(switch["mean"], np.float32)) / np.asarray(switch["std"], np.float32)).astype(np.float32)
    return logistic(z, *switch["p_window"]), logistic(z, *switch["p_ever"])


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney; ties broken by order)."""
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def standardize(scores: torch.Tensor) -> torch.Tensor:
    """z-score each row over its finite entries; -inf (never recommended) stays -inf."""
    fin = torch.isfinite(scores)
    n = fin.sum(1, keepdim=True)
    z = scores - torch.where(fin, scores, 0).sum(1, keepdim=True) / n
    return z / torch.where(fin, z, 0).pow(2).sum(1, keepdim=True).div(n).sqrt()


def full_history_strength(seq: dict, targets: np.ndarray, to_ids: np.ndarray, n_ids: int, taus):
    """Per target, over every earlier play of the listener: {tau: [batch, n_ids] log(1 + decayed play
    count)} and a [batch, n_ids] ever-played mask. Tracks the model doesn't know (id 0) are dropped."""
    items, times = seq["item"], seq["time"]
    strength = {tau: torch.zeros(len(targets), n_ids) for tau in taus}
    ever = torch.zeros(len(targets), n_ids, dtype=torch.bool)
    for r, (s, p) in enumerate(zip(user_starts(seq, targets), targets)):
        u, inv = np.unique(items[s:p], return_inverse=True)
        ids = torch.as_tensor(to_ids[u])
        keep = ids > 0
        ever[r, ids[keep]] = True
        age = (times[p] - times[s:p]).astype(np.float64)
        for tau in taus:
            v = np.log1p(np.bincount(inv, weights=np.exp(-age / tau), minlength=len(u)))
            strength[tau][r, ids[keep]] = torch.as_tensor(v, dtype=torch.float32)[keep]
    return strength, ever


def switched_scores(z, in_window, strength, p_window, p_ever, l_win: float, l_hist: float):
    """z + window bonus + history bonus, each scaled by (2p - 1) of its switch ([batch, 1] tensors)."""
    return z + l_win * (2 * p_window - 1) * in_window + l_hist * (2 * p_ever - 1) * strength


def hits_at_k(scores: torch.Tensor, true: torch.Tensor) -> np.ndarray:
    return ((scores > scores.gather(1, true)).sum(1) + 1 <= K).numpy()


def score_variants(seq, targets, score_fn, to_ids, n_skip, max_len, p_window, p_ever, configs, batch_size=128):
    """Hit at K per target for each config (l_win, l_hist, tau, switched) and the two oracle switches."""
    hits = {c: [] for c in [*configs, "oracle_window", "oracle_ever"]}
    taus = sorted({c[2] for c in configs})
    for j, (x, ts, true, _) in enumerate(history_batches(seq, targets, to_ids, max_len, batch_size)):
        rows = slice(j * batch_size, (j + 1) * batch_size)
        with torch.no_grad():
            s, _ = score_fn(x, ts)
        s = s.float().clone()
        s[:, :n_skip] = float("-inf")
        z = standardize(s)
        xt = torch.as_tensor(x)
        in_window = torch.zeros_like(z, dtype=torch.bool)
        in_window.scatter_(1, xt, xt > 0)
        in_window[:, 0] = False
        strength, ever = full_history_strength(seq, targets[rows], to_ids, z.shape[1], taus)
        tt = torch.as_tensor(true).unsqueeze(1)
        for name, mask in (("oracle_window", in_window), ("oracle_ever", ever)):
            hits[name].append(hits_at_k(torch.where(mask == mask.gather(1, tt), z, torch.tensor(float("-inf"))), tt))
        pw = torch.as_tensor(p_window[rows]).unsqueeze(1)
        pe = torch.as_tensor(p_ever[rows]).unsqueeze(1)
        for c in configs:
            l_win, l_hist, tau, switched = c
            gw, ge = (pw, pe) if switched else (torch.ones_like(pw), torch.ones_like(pe))
            hits[c].append(hits_at_k(switched_scores(z, in_window, strength[tau], gw, ge, l_win, l_hist), tt))
    return {c: np.concatenate(v).astype(float) for c, v in hits.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA)
    p.add_argument("--checkpoint", required=True, help="HSTU best.ckpt")
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--per-user", type=int, default=100)
    p.add_argument("--val-per-user", type=int, default=20)
    p.add_argument("--out", default="results/repeat_switch/hstu_s0")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seq = load_sequences(args.data)
    val, test = validation_targets(seq, args.val_per_user), sample_test_targets(seq, args.per_user, 0)
    fv, yw_val, ye_val = switch_features(seq, val, args.max_len)
    ft, yw_test, ye_test = switch_features(seq, test, args.max_len)
    switch = fit_switch(fv, yw_val, ye_val)
    probs = {"val": switch_probs(switch, fv), "test": switch_probs(switch, ft)}
    summary = {"validation_listens": len(val), "test_listens": len(test),
               "test_share": {"in_window": float(yw_test.mean()), "ever_played": float(ye_test.mean())},
               "test_auc": {"p_window": auc(probs["test"][0], yw_test), "p_ever": auc(probs["test"][1], ye_test)}}
    print(json.dumps(summary), flush=True)

    score_fn, to_ids, n_skip = model_scorer(load_checkpoint(args.checkpoint), seq["catalog"], "cpu")
    base = (0, 0, TAUS[0], True)
    grid = [base] + [(lw, lh, tau, sw) for sw in (True, False) for lw, lh, tau in itertools.product(L_WIN, L_HIST, TAUS)
                     if (lw or lh) and not (lh == 0 and tau != TAUS[0])]
    hv = score_variants(seq, val, score_fn, to_ids, n_skip, args.max_len, *probs["val"], grid)
    families = {"window": lambda c: c[1] == 0, "history": lambda c: c[0] == 0, "both": lambda c: True}
    chosen = {"hstu": base}
    for sw, suffix in ((True, ""), (False, "_no_switch")):
        for fam, ok in families.items():
            chosen[fam + suffix] = max((c for c in grid if c != base and c[3] == sw and ok(c)),
                                       key=lambda c: hv[c].mean())
    summary["validation_hr@10"] = {name: float(hv[c].mean()) for name, c in chosen.items()}
    print("chosen on validation:", {k: (v, round(hv[v].mean(), 4)) for k, v in chosen.items()}, flush=True)

    ht = score_variants(seq, test, score_fn, to_ids, n_skip, args.max_len, *probs["test"], sorted(set(chosen.values())))
    users = np.searchsorted(seq["starts"], test, side="right") - 1
    replay = seq["replay"][test]
    per = pd.DataFrame({"user": users, "replay": replay})
    for name, c in [*chosen.items(), ("oracle_window", "oracle_window"), ("oracle_ever", "oracle_ever")]:
        per[name] = ht[c].astype(np.int8)
    per.to_csv(out / "per_target.csv.gz", index=False)

    def paired(a, b):
        est, lo, hi = bootstrap_mean(per[a].to_numpy(float) - per[b].to_numpy(float), users)
        return {"diff": est, "ci95": [lo, hi]}

    test_res = {}
    for name in [*chosen, "oracle_window", "oracle_ever"]:
        h = per[name].to_numpy(bool)
        c = chosen.get(name)
        test_res[name] = {"settings": None if c is None else {"l_win": c[0], "l_hist": c[1], "tau_days": c[2] / DAY,
                                                              "switched": c[3]},
                          "hr@10": float(h.mean()), "replay_hr@10": float(h[replay].mean()),
                          "new_hr@10": float(h[~replay].mean())}
        if name != "hstu":
            test_res[name]["minus_hstu"] = paired(name, "hstu")
    summary["test"] = test_res
    summary["switch_minus_no_switch"] = {fam: paired(fam, fam + "_no_switch") for fam in families}
    write_json(summary, out / "summary.json")
    both = chosen["both"]
    write_json({**switch, "l_win": both[0], "l_hist": both[1], "tau_s": both[2], "max_len": args.max_len},
               out / "switch.json")
    print(json.dumps({k: summary[k] for k in ("test", "switch_minus_no_switch")}, indent=1))


if __name__ == "__main__":
    main()
