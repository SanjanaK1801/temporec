#!/bin/bash
# Zaratan (UMD) job script. Change the account and paths for another cluster.
#SBATCH --job-name=nt_baselines
#SBATCH --account=msml612-class
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/slurm/%x-%j.out

source $HOME/miniforge3/bin/activate temporec
cd ~/temporec
export LASTFM_DATA=/scratch/zt1/project/msml612/shared/next_song_prediction/data/processed_v2/lastfm
echo "commit: $(git rev-parse --short HEAD)"
python src/next_track_baselines.py --per-user 100 --seed 0