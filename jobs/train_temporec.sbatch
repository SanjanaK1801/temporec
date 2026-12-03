#!/bin/bash
# Zaratan (UMD) job script for TempoRec v1 (src/train_temporec.py), with the Slurm settings of
# jobs/train_lastfm.sbatch.
# Change the account, partition and data path for another cluster.
# Submit from the repository root (mkdir -p logs/slurm first; Slurm doesn't create it):
#   sbatch jobs/train_temporec.sbatch <seed> [extra train_temporec.py flags]
#   e.g. sbatch jobs/train_temporec.sbatch 0 --time-embeddings --repeat-gate --sample-frac 0.1 --epochs 2 --results results/debug_temporec.csv
#        sbatch jobs/train_temporec.sbatch 0 --time-embeddings
#        sbatch jobs/train_temporec.sbatch 0 --repeat-gate
#        sbatch jobs/train_temporec.sbatch 0 --time-embeddings --repeat-gate
#SBATCH --job-name=lfm_temporec
#SBATCH --account=msml612-class
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out

SEED=$1
shift
source $HOME/miniforge3/bin/activate temporec
cd "$SLURM_SUBMIT_DIR"
export LASTFM_DATA=${LASTFM_DATA:-/scratch/zt1/project/msml612/shared/next_song_prediction/data/processed_v2/lastfm}
echo "commit: $(git rev-parse --short HEAD)  seed: $SEED  flags: $@"
nvidia-smi --query-gpu=name,memory.total --format=csv
python src/train_temporec.py --seed $SEED --data "$LASTFM_DATA" "$@"
