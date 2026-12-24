#!/bin/bash
#SBATCH --job-name=ml4cv
#SBATCH --partition=l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch.hpc/luyao.ma/ml4cv/logs/%x_%j.out
#
# Train one model, then score it on the PRW test set.
#   sbatch [--partition=rtx2080] [--time=HH:MM:SS] [--job-name=NAME] [--mail-type=END,FAIL --mail-user=...] \
#          cluster/train.sbatch NAME [src.train flags...]
# Examples:
#   sbatch --job-name=softmax --partition=rtx2080 cluster/train.sbatch softmax --reid_loss softmax
#   sbatch --job-name=r101 --time=05:00:00 cluster/train.sbatch r101 --backbone resnet101 --batch_size 2
# Re-submitting the same NAME resumes from the last finished epoch (and skips straight to evaluation if done).
set -euo pipefail

NAME=$1; shift
BASE=/scratch.hpc/luyao.ma/ml4cv
RUNS=$BASE/runs
export TORCH_HOME=$BASE/torch_home          # pretrained ResNet weights (home quota is only ~400 MB)
source "$BASE/venv_ml4cv/bin/activate"
cd "$BASE/ML4CV"
echo "node: $(hostname)  job: $SLURM_JOB_ID  commit: $(git rev-parse --short HEAD)"
nvidia-smi -L

# Reading ~12k small files over NFS is slow: copy the dataset to the node-local disk first.
LOCAL=/tmp/ml4cv_$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
FRAMES=$(find "$BASE/data" -maxdepth 3 -type d -name frames | head -1 || true)
[ -n "$FRAMES" ] || { echo "no 'frames' folder under $BASE/data"; exit 1; }
cp -a "$(dirname "$FRAMES")" "$LOCAL/prw"
echo "dataset copied to $LOCAL/prw"

python -m src.train --root "$LOCAL/prw" --out "$RUNS/$NAME.pt" --workers "$SLURM_CPUS_PER_TASK" "$@"
python -m src.evaluate --root "$LOCAL/prw" --ckpt "$RUNS/$NAME.pt" --out "$RUNS/$NAME.eval.json" --top10_out "$RUNS/$NAME.top10.json"
python -m src.val_search --root "$LOCAL/prw" --ckpt "$RUNS/$NAME.pt" --out "$RUNS/$NAME.val.json"
