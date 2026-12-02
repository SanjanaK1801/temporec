# TempoRec: Time-Aware Next-Track Prediction with HSTU

DATA/MSML 612 Deep Learning group project: Fatima Wasim and Sanjana Reddy.
Proposal: [docs/proposal.pdf](docs/proposal.pdf).

## What this is

Music streaming services such as Spotify recommend the next song from what a listener played
before. A listening history is a time sequence: (track, artist, timestamp) events, unevenly spaced
and often thousands of events long.

Transformers are the standard model for such sequences. SASRec applied self-attention to next-item
prediction, and TiSASRec added the time gaps between events. [HSTU](https://arxiv.org/abs/2402.17152)
(Zhai et al., ICML 2024), from Meta, changes the attention mechanism and adds attention biases for
both position and the time between events. It reported clear gains over SASRec on MovieLens and
Amazon Books, but to our knowledge it has not been evaluated on a public music listening dataset.

Music listening is dominated by replays (repeat consumption; Anderson et al., WWW 2014). On our Last.fm 1K test listens, 76% of next plays are
tracks the listener has played before, but only 32% are among the last 200 plays that a sequence
model reads. Repeat-aware models such as RepeatNet (Ren et al., AAAI 2019) and PISA (Tran et al.,
RecSys 2024) handle replays explicitly. We reproduce HSTU on MovieLens-1M, apply it to Last.fm 1K,
and build **TempoRec v2**: a repeat-or-explore switch on top of a trained HSTU that gives the
listener's earlier tracks a bonus from their full history when it expects a replay, and turns the
bonus into a penalty when it expects something new.

**Headline result:** TempoRec v2 raises HR@10 from 0.208 (HSTU) to 0.232 (+11%) on 62,733 Last.fm
test listens, on replays and on new tracks at the same time, with every 95% interval above zero on
all three HSTU seeds.

## Research questions

Given a listener's chronologically ordered history of (track, artist, timestamp) events and the
time of the request, predict the next track they will play, as a ranked list over all tracks in the
catalog.

1. Does HSTU reproduce on MovieLens-1M, and does it predict the next track on music better than
   SASRec, BERT4Rec and simple baselines (most popular, recently played, frequency + recency)?
2. Does HSTU's time-aware attention help, on movies and on music? We switch it off on both
   datasets and compare.
3. Does an explicit repeat-or-explore decision over the listener's full history improve on HSTU,
   and does it help replays, new tracks, or both?

## Data

Both datasets are public and free for research use. Raw and processed data live in `data/` and are
never committed.

| Dataset | Role | Size (approx.) | Source |
|---|---|---|---|
| Last.fm 1K | Our problem: music listening | 19M events, 992 users | [Zenodo](https://zenodo.org/records/6090214) |
| MovieLens-1M | Reproduce the HSTU paper's results | 1M ratings, 6,040 users | [GroupLens](https://grouplens.org/datasets/movielens/1m/) |

Last.fm 1K holds each user's full listening history up to June 2009. Our pipeline builds a track
ID from the lowercased `artist - title`, drops two listens with impossible dates (2010 and 2013),
drops repeat scrobbles within 30 seconds, keeps tracks with at least 5 plays and users with at
least 20 events, and splits globally by time at the 80% and 90% points of all listens
(2008-10-10 and 2009-01-29) into train, validation and test. That leaves 17.4M listens from 983
users over 528K tracks. Validation and test only keep users and tracks seen in train: 1.5M
validation listens from 698 users and 1.3M test listens from 784 users. MovieLens-1M uses the
paper's leave-one-out protocol.

## Method

**Base models.** HSTU, SASRec and BERT4Rec come from
[RecTools](https://rectools.readthedocs.io/en/stable/examples/tutorials/transformers_HSTU_tutorial.html)
(Apache 2.0), which trains all three with the same loop, so they are compared fairly. We start
from the RecTools HSTU settings: 50-dimensional embeddings, 2 blocks (8 for HSTU-large), 200-event
histories, sampled-softmax loss with 128 negatives, learning rate 0.001, batch size 128. Training
stops when validation HR@10 has not improved for 10 epochs (epoch cap 40 on Last.fm, 200 on
MovieLens-1M), and the best epoch is the one scored on the test set. Last.fm 1K is fed as chunks of
each listener's history (`models.chunk_histories`), and replays are never filtered out of the
rankings.

**TempoRec v1** (`src/temporec.py`, `src/train_temporec.py`) adds two components inside HSTU,
trained end to end: cyclical hour-of-day and day-of-week embeddings, and a repeat-or-explore gate
that adds a learned bonus for tracks in the listener's recent plays. It reaches 0.193 HR@10, below
HSTU's 0.208; its gate barely follows how much each listener replays (correlation 0.05 across
listeners), and only 32% of next plays are in the window it sees. That led to v2.

**TempoRec v2** (`src/repeat_switch.py`) keeps a trained HSTU unchanged and re-ranks its scores for
each listen (z-scored over the catalog):

```text
score = z(HSTU) + l_win  * (2 p_window - 1) * [track is in the last 200 plays]
                + l_hist * (2 p_ever   - 1) * log(1 + sum over every earlier play of the track of exp(-age / tau))
```

`p_window` (the next play is in the last 200 plays) and `p_ever` (the next play is a track played
before) are logistic regressions on 9 features of the listener's recent behaviour: the replay share
of the last 1, 5 and 20 plays, of the 200-play window and of the whole history, minutes since the
last play, hours spanned by the last 20 plays, the share of distinct tracks in the last 50, and the
history length. A probability below 0.5 turns a bonus into a penalty, which protects new tracks
when the listener is about to explore. The switch is fitted on 13,486 validation listens;
`l_win`, `l_hist` and `tau` (7, 30 or 365 days) are chosen by validation HR@10, and the test set
is scored once. It needs no GPU and no retraining of HSTU.

`src/switch_net.py` trains the same switch as a neural network on HSTU's hidden state and the 9
features with the next-track loss; it is experimental and not part of the reported results.

## Evaluation

- **Full ranking** over every track in the catalog, no sampled negatives (Krichene and Rendle, 2020).
- **Last.fm 1K:** up to 100 test listens per listener, drawn once with a fixed seed (62,733 in
  all); every model and baseline is scored on the same listens. Each one is ranked from the 200
  plays before it, with the listen's own timestamp as the request time.
- **MovieLens-1M:** each user's held-out last rating (leave-one-out), as in the HSTU paper.
- **Metrics:** HR@10 (the true next item is in the top 10) and NDCG@10, on Last.fm also split into
  **replays** (tracks the listener played before) and **new tracks**, and catalog coverage@10.
- **Three training seeds** (0, 1, 2) for every main model, reported as mean ± standard deviation;
  ablations use seed 0. TempoRec v2's gains over HSTU have 95% intervals from 2,000 bootstrap
  resamples of listeners.
- **Training cost:** epochs run and minutes per epoch are recorded with every result.

## Results

All tables are generated from the files in `results/` by `python src/make_tables.py`
([results/tables.md](results/tables.md) has the full set).

**MovieLens-1M reproduction** (HR@10, mean ± std over 3 seeds):

| Model | Ours | HSTU paper | RecTools |
|---|---|---|---|
| SASRec | 0.2868 ± 0.0087 | 0.2853 | 0.2877 |
| BERT4Rec | 0.2263 ± 0.0102 | – | – |
| HSTU | 0.3253 ± 0.0111 | 0.3097 | 0.3226 |
| HSTU-large (8 blocks) | 0.3591 ± 0.0036 | 0.3294 | 0.3642 |
| HSTU, no time attention | 0.3033 ± 0.0016 | – | – |

**Last.fm 1K next-track prediction** (62,733 test listens):

| Model | Seeds | HR@10 | NDCG@10 | HR@10 replays | HR@10 new |
|---|---|---|---|---|---|
| Most popular | – | 0.0012 | 0.0007 | 0.0015 | 0.0005 |
| Recently played | – | 0.1101 | 0.0683 | 0.1450 | 0 |
| Frequency + recency (tuned) | – | 0.1180 | 0.0695 | 0.1555 | 0 |
| SASRec | 3 | 0.1776 ± 0.0022 | 0.0895 ± 0.0011 | 0.2001 | 0.1066 |
| HSTU | 3 | 0.2084 ± 0.0042 | 0.1075 ± 0.0027 | 0.2327 | 0.1319 |
| HSTU, no time attention | 3 | 0.2008 ± 0.0056 | 0.1042 ± 0.0038 | 0.2263 | 0.1204 |
| TempoRec v1 | 3 | 0.1928 ± 0.0048 | 0.0974 ± 0.0019 | 0.2340 | 0.0629 |
| **TempoRec v2** | 3 | **0.2318 ± 0.0031** | – | **0.2582** | **0.1484** |

**TempoRec v2 against HSTU, per HSTU seed** (HR@10 difference, 95% interval):

| HSTU seed | TempoRec v2 − HSTU | Switch alone (v2 − the same bonuses always on) |
|---|---|---|
| 0 | +0.022 [+0.019, +0.025] | +0.006 [+0.004, +0.008] |
| 1 | +0.021 [+0.018, +0.024] | +0.011 [+0.009, +0.013] |
| 2 | +0.027 [+0.023, +0.032] | +0.010 [+0.008, +0.013] |

![TempoRec v2 on replays and new tracks](figures/repeat_switch.png)

- **RQ1:** our HSTU matches or beats the published MovieLens-1M numbers, and on Last.fm it beats
  SASRec by 0.031 HR@10 on every seed, on replays and on new tracks.
- **RQ2:** HSTU's time-aware attention is worth 0.022 HR@10 on MovieLens-1M and 0.008 on Last.fm.
  Converting timestamps to each listener's local time and adding a time-of-day routine adds
  nothing further (+0.0004 [−0.0005, +0.0012] HR@10).
- **RQ3:** the full-history bonus alone helps replays but pushes new tracks down (0.117); the
  switch keeps the replay gain and lifts new tracks to 0.148. TempoRec v2 reaches about 61% of the
  gain of a perfect switch that knows whether the next track was played before (0.246).

## Repository layout

```text
src/          all code (run from the repo root: python src/<script>.py)
demo/         live demo app (Streamlit)
tests/        pytest unit tests (python -m pytest)
jobs/         Slurm job scripts for the Zaratan cluster
scripts/      data download
exploration/  first pass of the data pipeline, kept for the record
docs/         proposal, how to run, Zaratan run log
results/      result files of every reported run, and the tables
figures/      figures for the report and slides
data/, logs/  datasets, checkpoints and training logs, never committed
```

| Part | Files in `src/` |
|---|---|
| Data | `prepare_lastfm.py`, `split_lastfm.py`, `lastfm_data.py`, `dataset_figures.py` |
| Models | `models.py` (builders), `temporec.py` (TempoRec v1), `repeat_switch.py` (TempoRec v2), `switch_net.py` (neural switch, experimental) |
| Training | `train_movielens.py`, `train_lastfm.py`, `train_temporec.py`, `train_noartist.py` |
| Evaluation and baselines | `evaluation.py`, `next_track_eval.py`, `next_track.py`, `baselines.py`, `next_track_baselines.py`, `freq_recency.py` |
| Analyses and tables | `repeat_analysis.py`, `local_time.py`, `plot_repeat.py`, `make_tables.py` |
| Utilities | `checkpoint.py` (crash-safe writes), `load_checkpoint.py` (load trained models), `demo.py` (command-line demo) |

Branches: `main` <- `final` <- `interim` <- `tr/*`. All work lands through PRs.

## Setup and reproduction

```bash
conda create -n temporec python=3.11 -y && conda activate temporec
pip install -r requirements.txt
python -m pytest -q
bash scripts/download_data.sh          # Last.fm 1K and MovieLens-1M into data/raw
```

[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) lists every command in order: building the Last.fm data,
the MovieLens-1M reproduction, the Last.fm baselines and models, TempoRec v1 and v2, the analyses
and the results tables. The result files are committed, so the tables can be rebuilt without
retraining anything:

```bash
python src/make_tables.py              # prints the tables and writes results/tables.md
```

## Live demo

`demo/app.py` shows the next-track recommendations of HSTU and TempoRec v2 (HSTU re-ranked by the
learned repeat-or-explore switch over the listener's whole history) side by side with the
recently-played baseline, for three kinds of listener: a Last.fm username (its last 200 scrobbles,
fetched live and matched to the 2005-2009 catalog), a new listener who picks a few artists, or a
Last.fm 1K test listener (with all of their earlier listens, as in the evaluation), where the actual
next track from the data is shown, marked in each list, with each method's rank of it. For a
username, "Check against my real plays" hides each of the latest matched plays in turn and ranks it
from the plays before it. Sidebar controls set the request time (UTC) and scale TempoRec v2's repeat
bonuses. Usernames and scrobbles are never stored.

```bash
mkdir -p demo/checkpoints/hstu
cp logs/lightning/<hstu run>/version_*/checkpoints/best.ckpt demo/checkpoints/hstu/
cp results/repeat_switch/hstu_s0/switch.json demo/checkpoints/hstu/   # TempoRec v2, for the HSTU seed copied above
LASTFM_API_KEY=<key> streamlit run demo/app.py
```

A Last.fm API key is free at [last.fm/api/account/create](https://www.last.fm/api/account/create);
without one, the other two modes still work. Checkpoints are never committed.

## References

1. W.-C. Kang, J. McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018.
2. J. Li, Y. Wang, J. McAuley, *Time Interval Aware Self-Attention for Sequential Recommendation*, WSDM 2020.
3. J. Zhai et al., *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations*, ICML 2024. [arXiv:2402.17152](https://arxiv.org/abs/2402.17152). Official code: meta-recsys/generative-recommenders.
4. MTS, *RecTools: Transformers HSTU tutorial*, [RecTools documentation](https://rectools.readthedocs.io/en/stable/examples/tutorials/transformers_HSTU_tutorial.html), accessed Oct 2026. HSTU, SASRec and BERT4Rec implementations and HSTU training settings (Apache 2.0), adapted to our problem.
5. O. Celma, *Music Recommendation and Discovery*, Springer 2010. Dataset: Last.fm 1K on [Zenodo](https://zenodo.org/records/6090214), distributed with permission of Last.fm.
6. F. M. Harper, J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015.
7. W. Krichene, S. Rendle, *On Sampled Metrics for Item Recommendation*, KDD 2020.
8. F. Sun et al., *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer*, CIKM 2019.
9. V.-A. Tran, G. Salha-Galvan, B. Sguerra, R. Hennequin, *Transformers Meet ACT-R: Repeat-Aware and Sequential Listening Session Recommendation*, RecSys 2024. [arXiv:2408.16578](https://arxiv.org/abs/2408.16578).
10. P. Ren, Z. Chen, J. Li, Z. Ren, J. Ma, M. de Rijke, *RepeatNet: A Repeat Aware Neural Recommendation Machine for Session-based Recommendation*, AAAI 2019.
11. A. Anderson, R. Kumar, A. Tomkins, S. Vassilvitskii, *The Dynamics of Repeat Consumption*, WWW 2014.

## Development log

One issue, branch and PR per sub-task; the Status column is filled in automatically after every
merge into `interim`. Tracking issue [`[TR-0]`](https://github.com/SanjanaK1801/temporec/issues/1).

<!-- status:start -->
| ID | Sub-task | What is delivered | Status |
|---|---|---|---|
| TR-01 | Repository scaffold and conventions | This repo, pinned environment, README and proposal | Merged 2026-12-02 ([#12](https://github.com/SanjanaK1801/temporec/pull/12)), 3/3 done |
| TR-02 | Zaratan environment and job scripts | Conda env on Zaratan, GPU check and training job scripts | Merged 2026-12-02 ([#13](https://github.com/SanjanaK1801/temporec/pull/13)), 0/3 done |
| TR-03 | Last.fm pipeline and time split | Cleaned Last.fm 1K, 80/10/10 time split, dataset statistics and figures | Merged 2026-12-02 ([#14](https://github.com/SanjanaK1801/temporec/pull/14)), 0/6 done |
| TR-04 | Evaluation module and simple baselines | Shared `evaluate()` (HR, recall, NDCG, coverage at 10), most-popular and recently-played baselines, unit tests | Merged 2026-12-02 ([#15](https://github.com/SanjanaK1801/temporec/pull/15)), 2/2 done |
| TR-05 | Model builders and per-epoch logging | SASRec, BERT4Rec, HSTU, HSTU-large, TempoRec builders; per-epoch loss logs; early stopping | Merged 2026-12-02 ([#16](https://github.com/SanjanaK1801/temporec/pull/16)), 4/4 done |
| TR-06 | MovieLens-1M reproduction | SASRec, BERT4Rec, HSTU, HSTU-large, HSTU + genre and HSTU without time attention, 3 seeds, compared with the paper and RecTools numbers | Merged 2026-12-02 ([#17](https://github.com/SanjanaK1801/temporec/pull/17)), 4/4 done |
| TR-07 | Last.fm training and baselines | Most popular, recently played, SASRec, HSTU and HSTU without time attention on Last.fm, 3 seeds, replays and new tracks | Merged 2026-12-02 ([#18](https://github.com/SanjanaK1801/temporec/pull/18)), 0/4 done |
| TR-08 | TempoRec v1 on Last.fm | Time embeddings and a repeat-or-explore gate inside HSTU, with ablations | In progress ([#19](https://github.com/SanjanaK1801/temporec/pull/19), draft), 7/7 done |
| TR-09 | Epoch curves and results tables | Loss-by-epoch figures for every run and the results tables | In progress ([#20](https://github.com/SanjanaK1801/temporec/pull/20), draft), 0/3 done |
| TR-13 | Live demo app | Streamlit demo of HSTU and TempoRec v2 for a Last.fm username, a new listener or a dataset listener | In progress ([#26](https://github.com/SanjanaK1801/temporec/pull/26)) |
| TR-20 | Repeat analyses and TempoRec v2 | Frequency + recency baseline, replay analysis, TempoRec v2 on 3 HSTU seeds, local time of day | In progress ([#26](https://github.com/SanjanaK1801/temporec/pull/26)) |
<!-- status:end -->
