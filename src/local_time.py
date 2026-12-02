"""Is time of day a usable signal on Last.fm 1K once UTC is converted to each listener's own clock? (TR-20)

Last.fm 1K timestamps are UTC, so a shared hour-of-day embedding sees 22:00 in New York and 03:00
in Berlin as the same hour. Listener profiles give a country for most listeners; a country whose
zones all share one UTC offset gets that zone, and a few multi-offset countries get the zone most
of their population lives in (MAIN_ZONE: US -> New York, ...). Local times follow daylight saving.

1. Sanity: hour of day of training plays, pooled, in UTC and local time (peak and night trough).
2. Cross-listener transfer: P(artist | daypart x weekend) learned from half of the listeners, shrunk
   toward P(artist) by a pseudo-count m, scored on the other half as bits per play gained over
   P(artist). This is what a shared time-of-day embedding could learn; a per-listener time shift
   matters only here, since within one listener it cancels.
3. Personal routine: frequency + recency (freq_recency.py's validation choice) with each past play
   weighted up when it was played at a similar time of day to the request (and/or on the same kind
   of day), tuned on validation listens, then scored once on the 62,733 test listens, in UTC and
   local time, against plain frequency + recency with 95% listener-bootstrap intervals.

    python src/local_time.py

Writes local_time.json to --out.
"""
import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import torch

from checkpoint import write_json
from freq_recency import validation_targets
from lastfm_data import DATA, SPLIT_CODE, load_sequences, sample_test_targets
from next_track import catalog_ids, evaluate
from repeat_analysis import bootstrap_mean

PROFILES = "data/raw/lastfm-dataset-1K/userid-profile.tsv"
# Last.fm country names that differ from pytz's
ALIASES = {"United Kingdom": "GB", "Russian Federation": "RU", "Trinidad and Tobago": "TT", "Cote D'Ivoire": "CI",
           "Macedonia": "MK", "Bosnia and Herzegovina": "BA", "Korea, Democratic People's Republic of": "KP",
           "Congo, the Democratic Republic of the": "CD", "United States Minor Outlying Islands": "UM"}
# multi-offset countries: the zone most of the population lives in
MAIN_ZONE = {"US": "America/New_York", "CA": "America/Toronto", "RU": "Europe/Moscow", "BR": "America/Sao_Paulo",
             "AU": "Australia/Sydney", "MX": "America/Mexico_City", "ID": "Asia/Jakarta",
             "AR": "America/Argentina/Buenos_Aires", "KZ": "Asia/Almaty", "CL": "America/Santiago",
             "UA": "Europe/Kiev", "ES": "Europe/Madrid", "PT": "Europe/Lisbon"}
NAME_TO_CODE = {v: k for k, v in pytz.country_names.items()} | ALIASES
DAY = 86400
SHRINKAGE = [10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]
TOP_ARTISTS = 300
TAU, FLOOR = 86400.0, 0.01  # freq_recency.py's validation choice
ROUTINE_GRID = [(0, 0, 0)] + [(b, k, 0) for b, k in itertools.product([0.5, 2, 8], [2, 8])] + [(0, 0, 0.5)]


def country_zone(country):
    """(zone, "single" | "main") for a Last.fm profile country, or (None, None) if unknown or ambiguous."""
    code = NAME_TO_CODE.get(country) if isinstance(country, str) else None
    if not code or code not in pytz.country_timezones:
        return None, None
    zones = pytz.country_timezones[code]
    offsets = {tuple(pytz.timezone(z).utcoffset(datetime(2008, m, 15)) for m in (1, 7)) for z in zones}
    if len(offsets) == 1:
        return zones[0], "single"
    return (MAIN_ZONE[code], "main") if code in MAIN_ZONE else (None, None)


def local_times(seq: dict, user_zone: np.ndarray) -> np.ndarray:
    """Unix seconds shifted to each listener's wall clock (daylight-saving aware); UTC where no zone."""
    user_idx = np.repeat(np.arange(len(seq["starts"])), seq["ends"] - seq["starts"])
    utc = pd.to_datetime(seq["time"], unit="s", utc=True)
    out = np.asarray(seq["time"], dtype=np.int64).copy()
    for zone in pd.unique(user_zone[pd.notna(user_zone)]):
        ev = np.flatnonzero(np.isin(user_idx, np.flatnonzero(user_zone == zone)))
        offset = utc[ev].tz_convert(zone).map(lambda t: t.utcoffset().total_seconds()).to_numpy().astype(np.int64)
        out[ev] += offset
    return out


def is_weekend(t):
    return ((t // DAY + 3) % 7) >= 5  # 1970-01-01 was a Thursday


def transfer_bits(context, artist, fit, held, n_contexts, n_artists, m) -> float:
    """Bits per held-out play gained by P(artist | context) over P(artist), both from the fit plays."""
    joint = np.bincount(context[fit] * n_artists + artist[fit], minlength=n_contexts * n_artists)
    joint = joint.reshape(n_contexts, n_artists).astype(float)
    marg = (joint.sum(0) + 1) / (joint.sum() + n_artists)
    cond = (joint + m * marg) / (joint.sum(1, keepdims=True) + m)
    return float(np.mean(np.log2(cond[context[held], artist[held]] / marg[artist[held]])))


def routine_scorer(train_counts: np.ndarray, beta: float, kappa: float, gamma: float, tau=TAU, floor=FLOOR):
    """Frequency + recency with each play's weight times (1 + beta * exp(kappa * (cos(hour gap) - 1)))
    and (1 + gamma * [same weekday/weekend as the request]). beta = gamma = 0 is freq_recency_scorer."""
    tiebreak = torch.zeros(len(train_counts) + 1)
    tiebreak[1:] = torch.as_tensor(train_counts / max(train_counts.max(), 1) * 1e-6, dtype=torch.float32)

    def score_fn(x, ts):
        x = torch.as_tensor(x)
        ts = torch.as_tensor(ts, dtype=torch.float64)
        age = (ts[:, -1:] - ts[:, :-1]).clamp(min=0)
        weight = floor + torch.exp(-age / tau)
        hour_gap = 2 * np.pi * ((ts[:, :-1] - ts[:, -1:]) % DAY) / DAY
        same_daytype = (is_weekend(ts[:, :-1]) == is_weekend(ts[:, -1:])).double()
        weight = weight * (1 + beta * torch.exp(kappa * (torch.cos(hour_gap) - 1))) * (1 + gamma * same_daytype)
        scores = tiebreak.expand(len(x), -1).clone()
        scores.scatter_add_(1, x, weight.float() * (x > 0))
        return scores, None

    return score_fn


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DATA)
    p.add_argument("--profiles", default=PROFILES)
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--per-user", type=int, default=100)
    p.add_argument("--val-per-user", type=int, default=20)
    p.add_argument("--out", default="results/local_time.json")
    args = p.parse_args()

    prof = pd.read_csv(args.profiles, sep="\t")
    prof.columns = [c.strip("#").strip() for c in prof.columns]
    seq = load_sequences(args.data)
    n_users = len(seq["starts"])
    user_idx = np.repeat(np.arange(n_users), seq["ends"] - seq["starts"])
    zones = [country_zone(c) for c in prof.set_index("id").reindex(seq["users"])["country"]]
    user_zone = np.array([z for z, _ in zones], dtype=object)
    user_kind = np.array([k for _, k in zones], dtype=object)
    has_zone = pd.notna(user_zone)
    out = {"listeners": n_users, "single_offset": int((user_kind == "single").sum()),
           "main_zone": int((user_kind == "main").sum()), "no_zone": int((~has_zone).sum())}
    print(out, flush=True)
    clocks = {"utc": np.asarray(seq["time"], dtype=np.int64), "local": local_times(seq, user_zone)}
    train = seq["split"] == SPLIT_CODE["train"]

    # 1. sanity
    out["hour_of_day"] = {}
    for group, mask in (("single_offset", user_kind == "single"), ("us_new_york", user_zone == "America/New_York")):
        ev = train & mask[user_idx]
        for clock, t in clocks.items():
            share = np.bincount((t[ev] % DAY) // 3600, minlength=24) / max(ev.sum(), 1)
            out["hour_of_day"][f"{group}_{clock}"] = {"peak_hour": int(share.argmax()), "trough_hour": int(share.argmin()),
                                                      "share_03_07": float(share[3:7].sum()),
                                                      "min_max_ratio": float(share.min() / share.max()),
                                                      "share_by_hour": share.round(5).tolist()}
    print(json.dumps(out["hour_of_day"]), flush=True)

    # 2. cross-listener transfer
    feats = pd.read_parquet(f"{args.data}/item_features.parquet").set_index("id")["value"]
    artist_name = pd.Series(feats.reindex(seq["catalog"]).to_numpy())
    top = artist_name.value_counts().index[:TOP_ARTISTS]
    artist = pd.Categorical(artist_name.where(artist_name.isin(top), "other"),
                            categories=list(top) + ["other"]).codes[seq["item"]]
    zoned_users = np.flatnonzero(has_zone)
    out["cross_listener_transfer_bits"] = {}
    for clock, t in clocks.items():
        context = ((t % DAY) // (6 * 3600)) * 2 + is_weekend(t)  # 4 dayparts x weekend
        rng = np.random.default_rng(0)
        splits = [np.isin(user_idx, rng.choice(zoned_users, len(zoned_users) // 2, replace=False)) for _ in range(5)]
        out["cross_listener_transfer_bits"][clock] = {
            m: float(np.mean([transfer_bits(context, artist, train & fit, train & ~fit & has_zone[user_idx], 8,
                                            TOP_ARTISTS + 1, m) for fit in splits])) for m in SHRINKAGE}
    print(json.dumps(out["cross_listener_transfer_bits"]), flush=True)

    # 3. personal routine
    counts = np.bincount(seq["item"][train], minlength=seq["n_items"])
    ids = catalog_ids(seq["n_items"])
    val = validation_targets(seq, args.val_per_user)
    grid = []
    for beta, kappa, gamma in ROUTINE_GRID:
        res, _ = evaluate(routine_scorer(counts, beta, kappa, gamma), seq, val, ids, args.max_len, batch_size=256)
        grid.append({"beta": beta, "kappa": kappa, "gamma": gamma, "val_hr@10": res["all_hr@10"]})
        print(grid[-1], flush=True)
    best = max(grid, key=lambda r: r["val_hr@10"])
    test = sample_test_targets(seq, args.per_user, 0)
    users = np.searchsorted(seq["starts"], test, side="right") - 1
    _, base = evaluate(routine_scorer(counts, 0, 0, 0), seq, test, ids, args.max_len, batch_size=256)
    hit_base = (base["rank"] <= 10).to_numpy(float)
    routine = {"grid": grid, "best": best, "test_freq_recency_hr@10": float(hit_base.mean())}
    for clock, t in clocks.items():
        _, pt = evaluate(routine_scorer(counts, best["beta"], best["kappa"], best["gamma"]), dict(seq, time=t), test,
                         ids, args.max_len, batch_size=256)
        hit = (pt["rank"] <= 10).to_numpy(float)
        est, lo, hi = bootstrap_mean(hit - hit_base, users)
        routine[f"test_{clock}"] = {"hr@10": float(hit.mean()), "minus_freq_recency": est, "ci95": [lo, hi]}
    out["routine"] = routine
    print(json.dumps({k: v for k, v in routine.items() if k != "grid"}, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(out, args.out)


if __name__ == "__main__":
    main()
