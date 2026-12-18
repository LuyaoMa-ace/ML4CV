#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --partition=l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch.hpc/luyao.ma/ml4cv/logs/%x_%j.out
#
# Re-score finished checkpoints with the final protocol (same-camera gallery images excluded, i.e. ignore_cam_id=False)
# and save the top-10 hits of every query for the qualitative figures. No training happens here.
#   sbatch [--partition=rtx2080 --cpus-per-task=4 --mem=16G] [--time=HH:MM:SS] cluster/eval.sbatch NAME [NAME ...]
# Each NAME refers to $BASE/runs/NAME.pt and writes $BASE/runs/NAME.final.json and NAME.top10.json.
# Scoring one checkpoint takes ~35 min on an RTX 2080 Ti: ask for --time=HH:MM:SS accordingly when passing several names.
set -euo pipefail

BASE=/scratch.hpc/luyao.ma/ml4cv
RUNS=$BASE/runs
export TORCH_HOME=$BASE/torch_home
source "$BASE/venv_ml4cv/bin/activate"
cd "$BASE/ML4CV"
echo "node: $(hostname)  job: $SLURM_JOB_ID  commit: $(git rev-parse --short HEAD)"
nvidia-smi -L
[ "$#" -ge 1 ] || { echo "usage: sbatch cluster/eval.sbatch NAME [NAME ...]"; exit 1; }
for NAME in "$@"; do [ -f "$RUNS/$NAME.pt" ] || { echo "missing $RUNS/$NAME.pt"; exit 1; }; done

LOCAL=/tmp/ml4cv_$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
FRAMES=$(find "$BASE/data" -maxdepth 3 -type d -name frames | head -1 || true)
[ -n "$FRAMES" ] || { echo "no 'frames' folder under $BASE/data"; exit 1; }
cp -a "$(dirname "$FRAMES")" "$LOCAL/prw"
echo "dataset copied to $LOCAL/prw"

for NAME in "$@"; do
  echo "=== $NAME ==="
  python -m src.evaluate --root "$LOCAL/prw" --ckpt "$RUNS/$NAME.pt" \
         --thresholds 0.5 0.7 0.8 0.9 \
         --out "$RUNS/$NAME.final.json" --top10_out "$RUNS/$NAME.top10.json"
done
