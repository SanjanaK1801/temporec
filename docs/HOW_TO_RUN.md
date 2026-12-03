# How to run

Everything below starts from a fresh clone and reproduces every reported number. Training ran on
Zaratan (Linux, one A100 GPU per run); MovieLens-1M, TempoRec v2 and the analyses also run on a
laptop. To only rebuild the results tables from the committed result files, skip to step 8.

## 1. Install

```bash
git clone https://github.com/SanjanaK1801/temporec.git && cd temporec
conda create -n temporec python=3.11 -y && conda activate temporec
pip install -r requirements.txt
python -m pytest -q
```

`requirements.txt` caps `pyarrow` below 26: pyarrow 26 needs NumPy 2, and RecTools needs NumPy below 2.

## 2. Get the data (not included in the repo)

Last.fm 1K (Celma, 2010; Zenodo DOI 10.5281/zenodo.6090214) is distributed with permission of Last.fm for non-commercial use, so we do not redistribute it. Please reference Last.fm when using it. MovieLens-1M is from GroupLens.

```bash
bash scripts/download_data.sh
```

The script downloads both datasets into `data/raw`, and checks the Last.fm archive against the published MD5 (`a79a6808f54f73354789a9fb02cb1e41`). It needs `wget`, `tar`, `unzip` and `md5sum`.

## 3. Build the Last.fm data

```bash
RAW=data/raw/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv
OUT=data/processed_v2/lastfm
python src/prepare_lastfm.py --raw $RAW --out $OUT \
  --min-item-plays 5 --min-user-events 20 --dedupe-seconds 30 --last-date 2009-06-30
python src/split_lastfm.py --data $OUT --val-frac 0.1 --test-frac 0.1
python src/dataset_figures.py --data $OUT --out figures
```

Expected output: 17,406,337 events, 983 users, 528,287 tracks after cleaning; train 13,925,068, validation 1,513,590, test 1,269,816 events after the split.

Every Last.fm script reads `data/processed_v2/lastfm` by default; set `LASTFM_DATA` (or pass `--data`) to use another folder.

## 4. MovieLens-1M reproduction

About 10 to 60 minutes per run on a laptop. Results go to `results/movielens.csv`.

```bash
for s in 0 1 2; do
  for m in sasrec bert4rec hstu hstu_large temporec; do python src/train_movielens.py --model $m --seed $s; done
  python src/train_movielens.py --model hstu --no-time-attention --seed $s    # time-attention ablation
done
```

`temporec` on MovieLens-1M is HSTU with the movie genre as an item feature.

## 5. Last.fm baselines and models

```bash
python src/next_track_baselines.py --per-user 100 --seed 0    # most popular, recently played
python src/freq_recency.py                                    # frequency + recency, tuned on validation

for s in 0 1 2; do
  for m in sasrec hstu; do sbatch jobs/train_lastfm.sbatch $m $s; done
  sbatch jobs/train_lastfm.sbatch hstu $s --no-time-attention
done
sbatch jobs/train_lastfm.sbatch temporec 0                    # HSTU + artist feature
```

Without Slurm, run the same thing directly: `python src/train_lastfm.py --model hstu --seed 0 --epochs 40 --patience 10`. Results go to `results/lastfm.csv`, checkpoints to `logs/lightning/lastfm_<model>_s<seed>/version_*/checkpoints/best.ckpt`. On an A100 an HSTU epoch takes about 2 minutes and a run 15 to 17 epochs.

Quick check without a GPU (tiny sample, one epoch):

```bash
TEMPOREC_CPU=1 python src/train_lastfm.py --model sasrec --sample-frac 0.02 --epochs 1 --results results/debug.csv
```

## 6. TempoRec v1 (time features and a repeat gate inside HSTU)

```bash
for s in 0 1 2; do sbatch jobs/train_temporec.sbatch $s --time-embeddings --repeat-gate; done
sbatch jobs/train_temporec.sbatch 0 --time-embeddings                # components one at a time
sbatch jobs/train_temporec.sbatch 0 --repeat-gate
sbatch jobs/train_noartist.sbatch 0 --time-embeddings          # the same on HSTU without the artist
sbatch jobs/train_noartist.sbatch 0 --repeat-gate
```

Results go to `results/lastfm_temporec.csv` and `results/lastfm_noartist.csv`.

## 7. TempoRec v2 and the analyses

TempoRec v2 re-ranks a trained HSTU, so it needs the HSTU checkpoints from step 5 and no GPU. To skip training, download the published ones instead and pass them as `--checkpoint`:

```bash
for s in 0 1 2; do curl -L -o lastfm_hstu_s$s.ckpt https://github.com/SanjanaK1801/temporec/releases/download/hstu-checkpoints/lastfm_hstu_s${s}_best.ckpt; done
```

```bash
for s in 0 1 2; do
  CKPT=$(ls logs/lightning/lastfm_hstu_s$s/version_*/checkpoints/best.ckpt | tail -1)
  python src/repeat_switch.py --checkpoint $CKPT --out results/repeat_switch/hstu_s$s
done

# replay analysis by listener group (HSTU seed 0, TempoRec v1 seed 2)
python src/repeat_analysis.py \
  --hstu $(ls logs/lightning/lastfm_hstu_s0/version_*/checkpoints/best.ckpt | tail -1) \
  --temporec $(ls logs/lightning/lastfm_temporec+time+gate_s2/version_*/checkpoints/best.ckpt | tail -1)
python src/local_time.py       # time of day in each listener's local time
python src/plot_repeat.py      # figures/repeat_switch.png and figures/hour_of_day.png
```

The neural version of the switch (`src/switch_net.py`, results in `results/switch_net/`) needs the same HSTU checkpoints. The reported runs took 30 to 45 minutes each on a MacBook (`--device mps`; on a GPU, `sbatch jobs/switch_net.sbatch <seed> <flags>`):

```bash
for s in 0 1 2; do
  CKPT=$(ls logs/lightning/lastfm_hstu_s$s/version_*/checkpoints/best.ckpt | tail -1)
  python src/switch_net.py --checkpoint $CKPT --seed $s --out results/switch_net/hstu_s$s \
    --fixed-bonus results/repeat_switch/hstu_s$s/switch.json --aux-weight 1 \
    --repeat-switch results/repeat_switch/hstu_s$s/per_target.csv.gz \
    --train-per-user 40 --top-k 512 --batch-size 64 --epochs 10 --patience 2
done
```

`results/switch_net/aux_weight_s0` holds the seed-0 runs with `--aux-weight 0.1` and `10`, and `results/switch_net/learned_bonus_s0` the seed-0 run without `--fixed-bonus`.

## 8. Results tables and figures

```bash
python src/make_tables.py
python src/plot_results.py
```

`make_tables.py` prints the MovieLens-1M, Last.fm and TempoRec tables from the files in `results/` and writes them to `results/tables.md`. `plot_results.py` draws the evaluation figures from the same files into `figures/`: every Last.fm method on replays and new tracks, the test HR@10 of each training seed, TempoRec v2's and the neural switch's gain over HSTU per seed, the neural switch per epoch with learned and with fixed bonus sizes, and the MovieLens-1M reproduction.

## 9. Evaluation protocol

Each of up to 100 test listens per user (seeded) is scored on its own: the model ranks the whole catalog using that user's earlier listens (train, validation and earlier test), with the listen's timestamp as the request time. Metrics: HR@10, NDCG@10, catalog coverage, split into replays and new tracks.

## 10. Constraints

- Full training needs a GPU. We used one NVIDIA A100 (40 GB) on Zaratan.
- Cleaning the full file took about 3 minutes and peaked at about 10 GB of RAM (measured with Slurm's MaxRSS); the split and the data loader peaked at about 4 GB. Training memory depends on the model and is reported with the run results.
- Data: 19.15M listens (2.4 GB file). Housekeeping files and checkpoints go in `data/` and `logs/`, which Git ignores.
- Compute is a shared course allocation (A100 = 48 service units per hour), so the main models have three seeds and the ablations one (seed 0).
- Limits of the method: about 76% of sampled test listens are replays, 4% of events are dropped because their track or user is unseen in training, and ID-based models cannot score new tracks.
