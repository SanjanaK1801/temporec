"""Results tables for the report, built from the files in results/ (nothing is retrained).

Usage:
    python src/make_tables.py                 # prints the tables and writes results/tables.md

Models trained with several seeds are reported as mean ± standard deviation over the seeds. Every
Last.fm row is scored on the same 62,733 test listens; "replays" are listens of a track the listener
played before, "new" are the rest.
"""
import argparse
import glob
import json
import os

import pandas as pd

# HR@10 / NDCG@10 on MovieLens-1M, from the HSTU paper and from RecTools' HSTU tutorial
PUBLISHED = {
    "hstu": ("0.3097 / 0.1720", "0.3226 / 0.1880"),
    "hstu_large": ("0.3294 / 0.1893", "0.3642 / 0.2164"),
    "sasrec": ("0.2853 / 0.1603", "0.2877 / 0.1622"),
}
MOVIELENS_ROWS = [("sasrec", "SASRec"), ("bert4rec", "BERT4Rec"), ("hstu", "HSTU"),
                  ("hstu_large", "HSTU-large (8 blocks)"), ("hstu_notime", "HSTU, no time attention"),
                  ("temporec", "HSTU + genre feature")]
LASTFM_ROWS = [("lastfm.csv", "sasrec", "SASRec"), ("lastfm.csv", "hstu", "HSTU"),
               ("lastfm.csv", "hstu_notime", "HSTU, no time attention"),
               ("lastfm.csv", "temporec", "HSTU + artist feature"),
               ("lastfm_temporec.csv", "temporec+time+gate", "TempoRec v1 (time features + gate in HSTU)")]
V1_PARTS = [("lastfm_temporec.csv", "temporec+time", "HSTU + artist + time features"),
            ("lastfm_temporec.csv", "temporec+gate", "HSTU + artist + gate"),
            ("lastfm_temporec.csv", "temporec+time+gate", "HSTU + artist + time features + gate"),
            ("lastfm_noartist.csv", "hstu+time", "HSTU + time features"),
            ("lastfm_noartist.csv", "hstu+gate", "HSTU + gate")]


def mean_std(values: pd.Series) -> str:
    if len(values) == 1:
        return f"{values.iloc[0]:.4f}"
    return f"{values.mean():.4f} ± {values.std():.4f}"


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def movielens(results: str) -> str:
    df = pd.read_csv(f"{results}/movielens.csv")
    rows = []
    for key, name in MOVIELENS_ROWS:
        runs = df[df["model"] == key]
        paper, rectools = PUBLISHED.get(key, ("–", "–"))
        rows.append([name, len(runs), mean_std(runs["hr@10"]), mean_std(runs["ndcg@10"]), paper, rectools])
    return table(["Model", "Seeds", "HR@10", "NDCG@10", "Paper HR / NDCG", "RecTools HR / NDCG"], rows)


def lastfm_row(results: str, file: str, key: str, name: str) -> list:
    df = pd.read_csv(f"{results}/{file}")
    runs = df[df["model"] == key]
    return [name, len(runs), mean_std(runs["hr@10"]), mean_std(runs["ndcg@10"]),
            f"{runs['hr@10_replay'].mean():.4f}", f"{runs['hr@10_new'].mean():.4f}"]


def switch_summaries(results: str) -> list:
    files = sorted(glob.glob(f"{results}/repeat_switch/hstu_s*/summary.json"))
    return [(os.path.basename(os.path.dirname(f)), json.load(open(f))) for f in files]


def lastfm(results: str) -> str:
    base = json.load(open(f"{results}/next_track_baselines.json"))
    rows = []
    for key, name in [("most_popular", "Most popular"), ("recently_played", "Recently played")]:
        b = base[key]
        rows.append([name, "–", f"{b['all']['HR@10']:.4f}", f"{b['all']['NDCG@10']:.4f}",
                     f"{b['replay']['HR@10']:.4f}", f"{b['new']['HR@10']:.4f}"])
    fr = json.load(open(f"{results}/lastfm_freq_recency.json"))["test"]
    rows.append(["Frequency + recency (tuned)", "–", f"{fr['all_hr@10']:.4f}", f"{fr['all_ndcg@10']:.4f}",
                 f"{fr['replay_hr@10']:.4f}", f"{fr['new_hr@10']:.4f}"])
    rows += [lastfm_row(results, *r) for r in LASTFM_ROWS]
    v2 = pd.DataFrame([s["test"]["both"] for _, s in switch_summaries(results)])
    rows.append(["TempoRec v2 (HSTU + switched history bonus)", len(v2), mean_std(v2["hr@10"]), "–",
                 f"{v2['replay_hr@10'].mean():.4f}", f"{v2['new_hr@10'].mean():.4f}"])
    nets = pd.DataFrame([n["test"]["switch_net"] for _, n in switch_net_summaries(results)])
    if len(nets):
        rows.append(["Neural switch (MLP on HSTU's state, bonus sizes fixed)", len(nets), mean_std(nets["hr@10"]), "–",
                     f"{nets['replay_hr@10'].mean():.4f}", f"{nets['new_hr@10'].mean():.4f}"])
    return table(["Model", "Seeds", "HR@10", "NDCG@10", "HR@10 replays", "HR@10 new"], rows)


def switch_net_summaries(results: str) -> list:
    files = sorted(glob.glob(f"{results}/switch_net/hstu_s*/summary.json"))
    return [(os.path.basename(os.path.dirname(f)), json.load(open(f))) for f in files]


def ci(d: dict) -> str:
    return f"{d['diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def temporec_v2(results: str) -> str:
    rows = []
    for name, s in switch_summaries(results):
        t = s["test"]
        rows.append([name, f"{t['hstu']['hr@10']:.4f}", f"{t['both_no_switch']['hr@10']:.4f}",
                     f"{t['both']['hr@10']:.4f}", f"{t['oracle_ever']['hr@10']:.4f}",
                     ci(t["both"]["minus_hstu"]), ci(s["switch_minus_no_switch"]["both"])])
    return table(["HSTU checkpoint", "HSTU", "Bonus, no switch", "TempoRec v2", "Perfect switch",
                  "v2 − HSTU [95% CI]", "Switch alone [95% CI]"], rows)


def switch_net(results: str) -> str:
    rows = []
    variants = [("learned_bonus_s0", "seed 0, bonus sizes learned"), ("aux_weight_s0/aux0.1", "seed 0, fixed, aux weight 0.1"),
                ("hstu_s0", "seed 0, fixed, aux weight 1"), ("aux_weight_s0/aux10", "seed 0, fixed, aux weight 10"),
                ("hstu_s1", "seed 1, fixed, aux weight 1"), ("hstu_s2", "seed 2, fixed, aux weight 1")]
    for path, name in variants:
        f = f"{results}/switch_net/{path}/summary.json"
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        t = s["test"]["switch_net"]
        rows.append([name, f"{s['best_stop_hr@10']:.4f}", f"{t['hr@10']:.4f}", f"{t['replay_hr@10']:.4f}",
                     f"{t['new_hr@10']:.4f}", ci(t["minus_hstu"]),
                     ci(t["minus_repeat_switch"]) if "minus_repeat_switch" in t else "–"])
    return table(["Run", "Early-stopping HR@10", "Test HR@10", "Replays", "New", "− HSTU [95% CI]",
                  "− TempoRec v2 [95% CI]"], rows)


def v1_parts(results: str) -> str:
    return table(["Model (seed 0 unless stated)", "Seeds", "HR@10", "NDCG@10", "HR@10 replays", "HR@10 new"],
                 [lastfm_row(results, *r) for r in V1_PARTS])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/tables.md")
    args = p.parse_args()

    sections = [
        ("MovieLens-1M reproduction (leave-one-out, full ranking)", movielens(args.results)),
        ("Last.fm 1K next-track prediction (62,733 test listens)", lastfm(args.results)),
        ("TempoRec v2 on each HSTU seed (HR@10; intervals from 2,000 listener bootstrap resamples)",
         temporec_v2(args.results)),
        ("Neural switch (switch_net.py); the aux weight is chosen by early-stopping HR@10", switch_net(args.results)),
        ("TempoRec v1 components on Last.fm 1K", v1_parts(args.results)),
    ]
    text = "\n\n".join(f"## {title}\n\n{body}" for title, body in sections) + "\n"
    print(text)
    with open(args.out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
