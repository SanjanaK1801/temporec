# Time-Aware Next-Song Prediction

Testing the HSTU transformer on Last.fm music listening data, and extending it with **TempoRec**.

DATA/MSML 612 Deep Learning final project: Fatima Wasim and Sanjana Reddy.
Proposal: [docs/proposal.pdf](docs/proposal.pdf).

**Headline result.** On 62,733 Last.fm test listens ranked against all 500,864 tracks, HSTU reaches
0.208 HR@10 and TempoRec v2 0.232 (+11%, better on every seed, on replays and on new tracks).

## Quick start

Run every command from the repository root, in the `temporec` conda environment. No GPU is needed
unless you retrain the transformers.

| I want to... | Do steps | Time | Also needs |
|---|---|---|---|
| Check the code and rebuild every results table and figure | 1 | about 5 minutes | nothing else |
| Run the live demo and reproduce TempoRec v2 | 1, 2, 3 | about 30 minutes | about 5 GB of disk and 10 GB of RAM for the data |
| Retrain every model from scratch | 1, 2, then [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) | several GPU hours | an NVIDIA GPU (we used an A100) |

### Step 1. Install and check

```bash
git clone https://github.com/SanjanaK1801/temporec.git
cd temporec
conda create -n temporec python=3.11 -y
conda activate temporec
pip install -r requirements.txt

python -m pytest -q            # expect "100 passed" in about 10 seconds
python src/make_tables.py      # prints every results table and writes results/tables.md
python src/plot_results.py     # redraws the evaluation figures into figures/
```

Every reported run is saved in `results/`, so the last two commands reproduce the tables and
figures in this README exactly, without data or training.

### Step 2. Download and build the Last.fm data

The datasets are public but not included in the repo (Last.fm 1K is licensed for non-commercial
research). The download script needs `wget`; on macOS install it first with `brew install wget`.

```bash
bash scripts/download_data.sh  # Last.fm 1K (670 MB) and MovieLens-1M into data/raw

python src/prepare_lastfm.py \
  --raw data/raw/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv \
  --out data/processed_v2/lastfm \
  --min-item-plays 5 --min-user-events 20 --dedupe-seconds 30 --last-date 2009-06-30
python src/split_lastfm.py --data data/processed_v2/lastfm --val-frac 0.1 --test-frac 0.1
```

Cleaning takes about 3 minutes and up to 10 GB of RAM. Expected output: 17,406,337 listens, 983
users and 528,287 tracks after cleaning, then 13,925,068 / 1,513,590 / 1,269,816 listens in
train / validation / test.

### Step 3. Run the demo and TempoRec v2 with our trained HSTU

Download the trained HSTU (seed 0, 320 MB) from the
[hstu-checkpoints release](https://github.com/SanjanaK1801/temporec/releases/tag/hstu-checkpoints)
and put TempoRec v2's fitted switch next to it:

```bash
mkdir -p demo/checkpoints/hstu
curl -L -o demo/checkpoints/hstu/best.ckpt \
  https://github.com/SanjanaK1801/temporec/releases/download/hstu-checkpoints/lastfm_hstu_s0_best.ckpt
cp results/repeat_switch/hstu_s0/switch.json demo/checkpoints/hstu/

streamlit run demo/app.py      # open http://localhost:8501
```

The first launch loads the model for about a minute. The app opens on test listener
`user_000117`, whose real next track HSTU ranks 100th and TempoRec v2 3rd.

To reproduce TempoRec v2 on this checkpoint (seed 0: HR@10 0.2349 against HSTU's 0.2130), run
the command below. It scores every validation and test listen with HSTU, fits the switch on
validation listens and scores the test set once; on a laptop CPU this takes up to about an hour,
almost all of it HSTU scoring. The last line checks the result against the reported run:

```bash
python src/repeat_switch.py --checkpoint demo/checkpoints/hstu/best.ckpt --out results/check_v2_s0
cmp results/check_v2_s0/summary.json results/repeat_switch/hstu_s0/summary.json && echo "identical to the reported run"
```

### If something goes wrong

- **`pip install` fails on NumPy or pyarrow:** use a fresh Python 3.11 environment. RecTools needs
  NumPy below 2, so `requirements.txt` caps pyarrow below 26.
- **`download_data.sh` says `wget: command not found`:** install wget (`brew install wget` on
  macOS, `sudo apt install wget` on Ubuntu) and run it again.
- **The demo says the data or a checkpoint is missing:** it reads the data from
  `data/processed_v2/lastfm` (or the folder in `LASTFM_DATA`) and the model from
  `demo/checkpoints/hstu/best.ckpt`; do steps 2 and 3 first.
- **The demo's "Last.fm username" mode fails:** it needs a Last.fm API key (`LASTFM_API_KEY`, or
  paste it in the app), and Last.fm now limits recent scrobbles to keys of Pro subscribers. The
  other two modes need no key.
- **No GPU:** everything except retraining runs on a CPU. For a quick training check on a small
  sample, run `TEMPOREC_CPU=1 python src/train_lastfm.py --model sasrec --sample-frac 0.02
  --epochs 1 --results results/debug.csv` (about 3 minutes).

## Overview

Streaming services pick the next song from a listener's history of (track, artist, timestamp)
events. We test [HSTU](https://arxiv.org/abs/2402.17152) (Zhai et al., ICML 2024), Meta's
time-aware transformer recommender, on the public Last.fm 1K dataset, where it has not been
evaluated before to our knowledge.

**Problem statement.** Given a listener's history and the time of the request, rank all 500,864
tracks in the catalog for the next listen.

**Why it matters.** Next-song prediction drives autoplay and radio. Unlike movies, songs are
replayed constantly, in sessions and daily routines: 80.1% of Last.fm 1K listens replay a track the
listener played before, so when someone listens may matter as much as what they played. Repeat
consumption is well documented (Anderson et al., WWW 2014), and repeat-aware recommenders such as
RepeatNet (Ren et al., AAAI 2019) and PISA (Tran et al., RecSys 2024) handle replays explicitly.

## Approach and research questions

1. Reproduce HSTU on MovieLens-1M, the paper's dataset, to check our training against published
   numbers.
2. Train HSTU, SASRec and baselines on Last.fm 1K with a next-track test that scores replays and
   new tracks separately.
3. Build TempoRec: artist, time of day and a repeat-or-explore gate inside HSTU (v1), then a repeat
   switch over the full listening history (v2).

| | Question |
|---|---|
| **RQ1** | Does HSTU predict the next track better than SASRec, BERT4Rec and simple baselines? |
| **RQ2** | Does HSTU's time-aware attention matter more for music than for movies? |
| **RQ3** | Do music-specific additions improve HSTU, on replays, new tracks, or both? |

## Data

**Last.fm 1K** (Celma, 2010; [Zenodo](https://zenodo.org/records/6090214)): the full listening
history of 992 users up to June 2009. **MovieLens-1M** ([GroupLens](https://grouplens.org/datasets/movielens/1m/),
1M ratings by 6,040 users) is used for the reproduction. Both are public; raw and processed data
live in `data/` and are never committed.

| Cleaning step (`src/prepare_lastfm.py`) | Listens |
|---|---|
| Raw scrobbles, 992 users | 19,150,868 |
| Bad dates and double logs (less than 30 s apart) removed | 19,137,103 |
| Tracks with fewer than 5 plays and users with fewer than 20 listens removed | 17,406,337 |

| Global time split, 80/10/10 by listen time (`src/split_lastfm.py`) | Listens | Ends |
|---|---|---|
| Train | 13,925,068 | Oct 10, 2008 |
| Validation | 1,513,590 | Jan 29, 2009 |
| Test | 1,269,816 | Jun 19, 2009 |

After cleaning: 17.4M listens by 983 listeners, 2005 to 2009, over 528,287 tracks and 61,003
artists. A track is the lowercased "artist - title", since many rows have no MusicBrainz ID.
Validation and test keep only users and tracks seen in training, which removes 27% of raw test
listens.

## Tools and technologies

| Area | What we used |
|---|---|
| Modelling | PyTorch and PyTorch Lightning, with [RecTools](https://rectools.readthedocs.io/en/stable/examples/tutorials/transformers_HSTU_tutorial.html) 0.19: HSTU, SASRec and BERT4Rec share one training loop |
| Data | pandas, NumPy and Parquet (pyarrow) |
| Evaluation | Our own next-track scorer over the full catalog, bootstrap intervals over listeners |
| Compute | UMD Zaratan cluster, one NVIDIA A100 per Slurm job (one full HSTU run: about 32 minutes); MovieLens-1M on a MacBook (Apple MPS) |
| Demo | Streamlit app; Last.fm API to load a real listener's recent scrobbles |
| Engineering | GitHub pull requests on protected branches, GitHub Actions, pytest unit tests |

## Architecture

**System pipeline.** Raw scrobbles are cleaned, deduplicated and split by time. The transformers
(SASRec, HSTU, TempoRec) train on 200-play windows, and validation picks the best epoch. Every
model, trained or not, is scored by the same next-track loop: for each of 62,733 test listens, the
last 200 plays before it go in, all 500,864 tracks are ranked, and HR@10 and NDCG@10 come out,
for replays and new tracks separately. MovieLens-1M runs the same models with leave-one-out.

**HSTU** (as implemented in RecTools): track embeddings (50 dimensions) of the last 200 plays go
through HSTU blocks, which use pointwise attention with gating and a relative position and
time-gap bias, to a listener state that is compared with every track by cosine similarity. We use
the RecTools HSTU settings: 2 blocks (8 for HSTU-large), sampled-softmax loss with 128
negatives, learning rate 0.001, batch size 128, early stopping on validation HR@10 with patience
10 (epoch cap 40 on Last.fm, 200 on MovieLens-1M).

**TempoRec v1** (`src/temporec.py`, `src/train_temporec.py`): music-specific parts inside HSTU,
trained end to end.

- **Artist:** an artist embedding added to each track's embedding (item feature).
- **Time of day:** the hour and weekday of each play and of the request, as sin/cos features
  through a linear layer.
- **Repeat-or-explore gate:** `g = sigmoid(w · state)` weights a bonus for recent plays,
  `score = cosine + g · scale · log(1 + activation)`, where a track's activation sums its recent
  plays with a learned decay.

**TempoRec v2** (`src/repeat_switch.py`): re-ranks a trained HSTU with a learned repeat-or-explore
switch, with no GPU training. HSTU's scores for every track are z-scored, then

```text
score = z(HSTU) + λ_win  · (2·p_window − 1) · [track is in the last 200 plays]
                + λ_hist · (2·p_ever   − 1) · log(1 + Σ over every earlier play of the track e^(−age/τ))
```

- **The switch:** two logistic regressions on 9 history features, such as the replay share of
  recent plays and the time since the last play. `p_window`: is the next play in the last 200?
  `p_ever`: was it ever played?
- **Why it can explore:** below 0.5 a bonus becomes a penalty, so old tracks drop when a listener
  is about to try something new. λ and τ are fitted on validation listens only, and the test set
  is scored once.
- **As a neural network** (`src/switch_net.py`): an MLP on HSTU's hidden state and the same 9
  features gives `p_window` and `p_ever`, trained with the next-track loss plus a loss on the two
  labels, with HSTU frozen and the bonus sizes fixed at v2's.

## Live demo

`demo/app.py` shows the next-track recommendations of HSTU and TempoRec v2 (HSTU re-ranked by the
learned repeat-or-explore switch over the listener's whole history) side by side with the
recently-played baseline, for three kinds of listener: a Last.fm username (its last 200 scrobbles,
fetched live and matched to the 2005-2009 catalog), a new listener who picks a few artists, or a
Last.fm 1K test listener (with all of their earlier listens, as in the evaluation), where the actual
next track from the data is shown, marked in each list, with each method's rank of it. For a
username, "Check against my real plays" hides each of the latest matched plays in turn and ranks it
from the plays before it. Sidebar controls set the request time (UTC) and scale TempoRec v2's repeat
bonuses. Usernames and scrobbles are never stored. To run it, follow [Quick start](#quick-start),
steps 1 to 3.

![The demo on a Last.fm 1K test listener: the real next track is ranked 100th by HSTU and 3rd by TempoRec v2](figures/demo_screenshot.png)

The app opens on test listener `user_000117`, whose real next track HSTU ranks 100th and TempoRec v2
3rd. The username mode needs a Last.fm API key (`LASTFM_API_KEY`, or paste it in the app); Last.fm now
limits recent-scrobble requests to keys of Pro subscribers, and the other two modes need no key.

The trained HSTU checkpoints (seeds 0, 1 and 2, about 320 MB each) are not in the repo; they are
attached to the [hstu-checkpoints release](https://github.com/SanjanaK1801/temporec/releases/tag/hstu-checkpoints),
with their SHA-256 sums.

## Evaluation

- **Full-catalog ranking:** every model ranks all 500,864 tracks, with no sampled negatives,
  because sampled metrics can change which model looks best (Krichene and Rendle, 2020).
- **Next-track test:** up to 100 test listens per user, with a fixed seed (62,733 in all). Each
  is ranked from the 200 plays just before it, at its own timestamp.
- **HR@10 and NDCG@10:** HR@10 asks whether the real next track is in the top 10; NDCG@10 also
  rewards ranking it higher. Coverage@10 tracks catalog spread.
- **Replays and new tracks, separately:** 75.9% of test targets are replays. A recently-played
  list wins those easily but can never find a new track.
- **Seeds:** the transformers are trained with seeds 0, 1 and 2 and reported as mean ± standard
  deviation; TempoRec v2's gains have 95% intervals from 2,000 bootstrap resamples of listeners.

## Results

All tables are generated from the files in `results/` by `python src/make_tables.py`
([results/tables.md](results/tables.md) has the full set), and the figures by
`python src/plot_results.py` and `python src/plot_repeat.py`.

**Our training reproduces HSTU on MovieLens-1M.** SASRec, HSTU and HSTU-large land within about 0.005
HR@10 of RecTools, and the ranking of models matches the paper. Seeds differ by about ±0.01, so
smaller gaps aren't meaningful; the genre feature doesn't help.

| Model | HR@10 (3 seeds) | NDCG@10 | HSTU paper | RecTools |
|---|---|---|---|---|
| SASRec | 0.2868 ± 0.0087 | 0.1621 ± 0.0042 | 0.2853 / 0.1603 | 0.2877 / 0.1622 |
| BERT4Rec | 0.2263 ± 0.0102 | 0.1218 ± 0.0059 | – | – |
| HSTU | 0.3253 ± 0.0111 | 0.1875 ± 0.0086 | 0.3097 / 0.1720 | 0.3226 / 0.1880 |
| HSTU-large | 0.3591 ± 0.0036 | 0.2122 ± 0.0024 | 0.3294 / 0.1893 | 0.3642 / 0.2164 |
| TempoRec (HSTU + genre) | 0.3216 ± 0.0130 | 0.1857 ± 0.0103 | – | – |

![MovieLens-1M HR@10: ours against the HSTU paper and RecTools](figures/movielens.png)

**HSTU is the best model on music (RQ1).** It leads SASRec on every seed, and it beats frequency
+ recency, a rule tuned on validation, in every listener group: by +0.109 HR@10 for rare repeaters
and still +0.053 for heavy repeaters.

| Last.fm next-track test | HR@10 | NDCG@10 | Replays | New tracks |
|---|---|---|---|---|
| Most popular | 0.0012 | 0.0007 | 0.0015 | 0.0005 |
| Recently played | 0.1101 | 0.0683 | 0.1450 | 0 (can't find new tracks) |
| Frequency + recency | 0.1180 | 0.0695 | 0.1555 | 0 (can't find new tracks) |
| SASRec | 0.1776 ± 0.0022 | 0.0895 ± 0.0011 | 0.2001 | 0.1066 |
| HSTU | 0.2084 ± 0.0042 | 0.1075 ± 0.0027 | 0.2327 | 0.1319 |

![Last.fm HR@10 on replays and new tracks for every method](figures/lastfm_models.png)

![Test HR@10 of each training seed](figures/lastfm_seeds.png)

**Time gaps help a little; the clock doesn't help at all (RQ2).** Switching off HSTU's time-gap
attention costs 0.008 HR@10 on Last.fm (−3.6%) and 0.022 on MovieLens-1M (−6.8%), lower on every
seed of both datasets. The drop is bigger on movies, the opposite of our hypothesis; without it,
HSTU trains 3× faster per epoch. Time of day does not help either: hour and weekday embeddings
cost 0.014 HR@10 on plain HSTU, in each listener's local time there is still no signal shared
across listeners, and a personal time-of-day routine adds +0.0004 [−0.0005, +0.0012] on test.

**TempoRec v1 did not beat plain HSTU.** Over 3 seeds it reaches 0.1928 ± 0.0048 against HSTU's
0.2084 ± 0.0042 (−0.016). The gate trades discovery away: replays recover to HSTU's level, but
new-track accuracy halves, and the gate is about as high before new tracks as before replays, so
it can't tell when to switch.

| Ablation ladder, seed 0 | HR@10 | Replays | New tracks |
|---|---|---|---|
| HSTU | 0.2130 | 0.2371 | 0.1370 |
| + artist | 0.1950 | 0.2208 | 0.1134 |
| + time-of-day embeddings | 0.1975 | 0.2221 | 0.1199 |
| + repeat-or-explore gate | 0.1959 | 0.2368 | 0.0670 |
| Full TempoRec v1 | 0.1894 | 0.2309 | 0.0586 |

Each "+" row adds to HSTU + artist. Without the artist feature, time embeddings and the gate each
still cost about 0.013.

**Looking past HSTU's last 200 plays: TempoRec v2 (RQ3).** Only 32% of next plays are in HSTU's
last 200 plays, but 76% are tracks the listener played at some point. A full-history bonus that is
always on helps replays but pushes new tracks down; the switch keeps the replay gain and lifts new
tracks above HSTU.

| HR@10, mean of HSTU seeds 0, 1 and 2 | HR@10 | Replays | New tracks |
|---|---|---|---|
| HSTU | 0.2084 | 0.233 | 0.132 |
| Full-history bonus, always on | 0.2227 | 0.256 | 0.117 |
| **TempoRec v2 (switched)** | **0.2318 ± 0.0031** | **0.258** | **0.148** |
| Ceiling: perfect "played before?" | 0.2463 | 0.268 | 0.179 |
| Ceiling: perfect "in last 200?" | 0.2855 | – | – |

TempoRec v2 beats HSTU on every seed: +0.022 [0.019, 0.025], +0.021 [0.018, 0.024] and +0.027
[0.023, 0.032] HR@10 (95% intervals over listeners), +0.023 ± 0.003 on average (+11%). The switch
alone, against the same bonuses always on, adds +0.006 to +0.011 on each seed.

The switch also works as a trained network. The neural switch reaches 0.2292 ± 0.0076 over the
three seeds, beating HSTU on every seed (+0.021 ± 0.004); it matches v2 on seeds 0 and 1 and is
0.010 lower on seed 2. Its auxiliary-loss weight (1) was chosen among 0.1, 1 and 10 on seed 0's
early-stopping listens. Learning the bonus sizes as well fails: they grow every epoch, because
boosting every old track lowers the next-track loss, and HR@10 falls to 0.184 on seed 0 with
new-track accuracy at 0.072 (`results/switch_net/learned_bonus_s0`).

![The neural switch per epoch: learned bonus sizes fall below HSTU while the sizes grow; fixed sizes stay above it](figures/switch_net_epochs.png)

![TempoRec v2 on replays and new tracks](figures/repeat_switch.png)

![Gain over HSTU on each seed: TempoRec v2, its switch alone, and the neural switch](figures/temporec_v2_gains.png)

**What the results say about our three questions**

| Question | Answer | Evidence (Last.fm HR@10) |
|---|---|---|
| RQ1 · HSTU vs older models and baselines | Yes, HSTU is best | 0.208 vs SASRec 0.178, frequency + recency 0.118, recently played 0.110 |
| RQ2 · Does time attention matter more for music? | No, more for movies | Without it: −0.008 on Last.fm, −0.022 on MovieLens-1M |
| RQ3 · Do music-specific additions help? | Not the trained parts; yes, the v2 switch | v1: −0.016 over 3 seeds; time of day adds nothing. v2: +0.023 over 3 seeds; the neural switch: +0.021 |

HSTU is the best model on music, but it can't see past its last 200 plays. A learned
repeat-or-explore switch over the full history fixes that, and both replays and new tracks improve.

## Limitations and future scope

**Limitations**

- TempoRec v2 re-ranks a frozen HSTU and uses hand-designed features.
- ID-based models can't score unseen tracks, so 27% of raw test listens were excluded.
- Last.fm 1K ends in 2009 and has 992 mostly heavy listeners; a listener today matches under 10%
  of their plays to the catalog.
- Time features use UTC; local time was tested afterwards and showed no usable signal either.

**Future scope**

- Learn the bonus sizes end to end too: the neural switch with them fixed beats HSTU on every
  seed, but learned freely they over-boost replays; a ranking-aware loss may fix that.
- Newer data: ListenBrainz dumps (CC0, real timestamps), since LFM-1b and LFM-2b were withdrawn.
- A gate trained with an explicit signal for new tracks, so it learns when to explore.
- Content features for unseen tracks, and public deployment on Streamlit Community Cloud.

## Full reproduction

[Quick start](#quick-start) covers installing, rebuilding the tables and figures, building the
data, the demo and TempoRec v2. [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) lists every remaining
command in order, with where each result is written:

| Step in HOW_TO_RUN | What it reproduces | Hardware and time |
|---|---|---|
| 4 | MovieLens-1M reproduction, 3 seeds | laptop, 10 to 60 minutes per run |
| 5 | Last.fm baselines, SASRec and HSTU, 3 seeds | GPU, about 35 minutes per HSTU run on an A100 |
| 6 | TempoRec v1 and its ablations | GPU, 47 to 82 minutes per run |
| 7 | TempoRec v2, the neural switch and the analyses | laptop, with the published checkpoints |
| 8 | Every results table and figure | laptop, seconds |

Training jobs were run on the Zaratan cluster with the Slurm scripts in `jobs/`; each script runs
the same Python command shown in HOW_TO_RUN, so they also run directly on any machine with a GPU.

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
| Models | `models.py` (builders), `temporec.py` (TempoRec v1), `repeat_switch.py` (TempoRec v2), `switch_net.py` (TempoRec v2's switch as a neural network) |
| Training | `train_movielens.py`, `train_lastfm.py`, `train_temporec.py`, `train_noartist.py` |
| Evaluation and baselines | `evaluation.py`, `next_track_eval.py`, `next_track.py`, `baselines.py`, `next_track_baselines.py`, `freq_recency.py` |
| Analyses and tables | `repeat_analysis.py`, `local_time.py`, `plot_repeat.py`, `plot_results.py`, `make_tables.py` |
| Utilities | `checkpoint.py` (crash-safe writes), `load_checkpoint.py` (load trained models), `demo.py` (command-line demo) |

Branches: `main` <- `interim` <- `tr/*`. All work lands through PRs.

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
| TR-08 | TempoRec v1 on Last.fm | Time embeddings and a repeat-or-explore gate inside HSTU, with ablations | Merged 2026-12-02 ([#19](https://github.com/SanjanaK1801/temporec/pull/19)), 7/7 done |
| TR-09 | Epoch curves and results tables | Loss-by-epoch figures for every run and the results tables | Merged 2026-12-03 ([#20](https://github.com/SanjanaK1801/temporec/pull/20)) |
| TR-13 | Live demo app | Streamlit demo of HSTU and TempoRec v2 for a Last.fm username, a new listener or a dataset listener | Merged 2026-12-02 ([#26](https://github.com/SanjanaK1801/temporec/pull/26)) |
| TR-20 | Repeat analyses and TempoRec v2 | Frequency + recency baseline, replay analysis, TempoRec v2 on 3 HSTU seeds, local time of day | Merged 2026-12-03 ([#34](https://github.com/SanjanaK1801/temporec/pull/34)) |
<!-- status:end -->
