#!/bin/bash
#SBATCH --job-name=reeval
#SBATCH --partition=l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch.hpc/luyao.ma/ml4cv/logs/%x_%j.out
#
# Re-score finished checkpoints on the test and validation frames with ignore_cam_id=True. No training.
#   sbatch [--partition=rtx2080 --cpus-per-task=4 --mem=16G] cluster/reeval.sbatch NAME [NAME ...]
# Writes NAME.cam.eval.json, NAME.cam.top10.json and NAME.cam.val.json, leaving the earlier files untouched.
# Already finished names are skipped, so a job that ran out of time can simply be submitted again.
set -euo pipefail

BASE=/scratch.hpc/luyao.ma/ml4cv
RUNS=$BASE/runs
export TORCH_HOME=$BASE/torch_home
source "$BASE/venv_ml4cv/bin/activate"
cd "$BASE/ML4CV"
echo "node: $(hostname)  job: $SLURM_JOB_ID  commit: $(git rev-parse --short HEAD)"
nvidia-smi -L
[ "$#" -ge 1 ] || { echo "usage: sbatch cluster/reeval.sbatch NAME [NAME ...]"; exit 1; }
for NAME in "$@"; do [ -f "$RUNS/$NAME.pt" ] || { echo "missing $RUNS/$NAME.pt"; exit 1; }; done

LOCAL=/tmp/ml4cv_$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
FRAMES=$(find "$BASE/data" -maxdepth 3 -type d -name frames | head -1 || true)
[ -n "$FRAMES" ] || { echo "no 'frames' folder under $BASE/data"; exit 1; }
cp -a "$(dirname "$FRAMES")" "$LOCAL/prw"
echo "dataset copied to $LOCAL/prw"

for NAME in "$@"; do
  [ -f "$RUNS/$NAME.cam.val.json" ] && { echo "=== $NAME already done ==="; continue; }
  echo "=== $NAME ==="
  python -m src.evaluate --root "$LOCAL/prw" --ckpt "$RUNS/$NAME.pt" --out "$RUNS/$NAME.cam.eval.json" --top10_out "$RUNS/$NAME.cam.top10.json"
  python -m src.val_search --root "$LOCAL/prw" --ckpt "$RUNS/$NAME.pt" --out "$RUNS/$NAME.cam.val.json"
done
