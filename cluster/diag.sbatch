#!/bin/bash
#SBATCH --job-name=detdiag
#SBATCH --partition=l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch.hpc/luyao.ma/ml4cv/logs/%x_%j.out
#
# Measure the detection quality (AP@0.5, recall, precision) of finished checkpoints on the PRW test frames.
# No training, no re-ID ranking: only the detector outputs are scored (src/detection_diagnostics.py).
#   sbatch [--partition=rtx2080 --cpus-per-task=4 --mem=16G] [--time=HH:MM:SS] cluster/diag.sbatch NAME [NAME ...]
# Each NAME refers to $BASE/runs/NAME.pt and writes $BASE/runs/NAME.detdiag.json (about 30 min per checkpoint on a GPU).
set -euo pipefail

BASE=/scratch.hpc/luyao.ma/ml4cv
RUNS=$BASE/runs
export TORCH_HOME=$BASE/torch_home
source "$BASE/venv_ml4cv/bin/activate"
cd "$BASE/ML4CV"
echo "node: $(hostname)  job: $SLURM_JOB_ID  commit: $(git rev-parse --short HEAD)"
nvidia-smi -L
[ "$#" -ge 1 ] || { echo "usage: sbatch cluster/diag.sbatch NAME [NAME ...]"; exit 1; }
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
  python -m src.detection_diagnostics --root "$LOCAL/prw" --ckpt "$RUNS/$NAME.pt" --out "$RUNS/$NAME.detdiag.json"
done
