#!/bin/bash
# Zaratan (UMD) job script. Change the account, partition and paths for another cluster.
# Usage: sbatch jobs/train_lastfm.sbatch <model> <seed> [extra train_lastfm.py flags]
#   e.g. sbatch jobs/train_lastfm.sbatch hstu 0
#        sbatch jobs/train_lastfm.sbatch hstu 0 --no-time-attention
#SBATCH --job-name=lfm_train
#SBATCH --account=msml612-class
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out

MODEL=$1
SEED=$2
shift 2
source $HOME/miniforge3/bin/activate temporec
cd ~/temporec
export LASTFM_DATA=/scratch/zt1/project/msml612/shared/next_song_prediction/data/processed_v2/lastfm
echo "commit: $(git rev-parse --short HEAD)  model: $MODEL  seed: $SEED  extra: $@"
python src/train_lastfm.py --model $MODEL --seed $SEED --epochs 40 --patience 10 --results results/lastfm.csv "$@"