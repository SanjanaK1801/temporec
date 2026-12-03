# First pass of the data pipeline

The first version of the Last.fm 1K pipeline, run on Zaratan before the final cleaning settings
were fixed. It is kept for the record: the reported results use `src/prepare_lastfm.py` and
`src/split_lastfm.py` (see `docs/HOW_TO_RUN.md`), which add the 30-second deduplication of
repeat scrobbles and drop the listens with impossible dates.

| File | What it does |
|---|---|
| `explore_raw.py` | Reads the first 100,000 rows of the raw file to check its columns |
| `clean_lastfm.py`, `clean_lastfm.sbatch` | First cleaning pass: a track is the lowercased (artist, title), tracks with fewer than 5 plays and users with fewer than 20 listens are dropped |
| `eda_lastfm.py`, `eda_lastfm.sbatch` | Exploratory figures of the first-pass data, in `figures/` |
| `split_lastfm_first_pass.py`, `split_lastfm.sbatch` | First train, validation and test split of that data |

The scripts read and write the shared project folder on Zaratan
(`/scratch/zt1/project/msml612/shared/next_song_prediction/data`). Run them from the repo root,
for example `sbatch exploration/clean_lastfm.sbatch`.
