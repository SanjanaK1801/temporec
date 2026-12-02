#!/bin/bash
# Zaratan (UMD) job script for the neural switch (src/switch_net.py), with the Slurm settings of
# jobs/train_temporec.sbatch.
# Change the account, partition and paths for another cluster.
# Submit from the repository root (mkdir -p logs/slurm first; Slurm doesn't create it):
#   sbatch jobs/switch_net.sbatch <seed> [extra switch_net.py flags]
#   e.g. sbatch jobs/switch_net.sbatch 0 --sample-users 20 --epochs 2 --out results/debug_switch_net
#        sbatch jobs/switch_net.sbatch 0
#        sbatch jobs/switch_net.sbatch 0 --finetune-hstu --out results/switch_net/hstu_s0_finetune
#SBATCH --job-name=lfm_switch_net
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
CHECKPOINTS=${CHECKPOINTS:-/scratch/zt1/project/msml612/shared/next_song_prediction/checkpoints}
echo "commit: $(git rev-parse --short HEAD)  seed: $SEED  flags: $@"
nvidia-smi --query-gpu=name,memory.total --format=csv
python src/switch_net.py --seed $SEED --data "$LASTFM_DATA" --checkpoint "$CHECKPOINTS/lastfm_hstu_s${SEED}_best.ckpt" \
    --out results/switch_net/hstu_s$SEED --repeat-switch results/repeat_switch/hstu_s$SEED/per_target.csv.gz "$@"
