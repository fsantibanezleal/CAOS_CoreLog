#!/usr/bin/env bash
# Run the ladder's methods without fine-tuning (BL-006): L-1 (SVM, random forest), L-2 (the shipped nearest-centroid
# baseline) and the DINOv2 linear probe of L-5: features once per variant, then per method the selection and every run.
# Resumable: cached features and runs with a manifest are skipped. Never in CI (ADR-0074).
# Usage: scripts/run_classical.sh <training root> <data root> <models root> [method ...]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export CORELOG_TRAINING="$1" CORELOG_DATA="$2" CORELOG_MODELS="$3"
export PYTHONUNBUFFERED=1 CORELOG_DCID_CACHE="$2/dcid/study" HF_HOME="$3/hf" TORCH_HOME="$3/torch" HF_HUB_DISABLE_SYMLINKS_WARNING=1
shift 3
methods=("$@")
[ ${#methods[@]} -eq 0 ] && methods=(nearest_centroid dinov2_vits14_linear random_forest svm_rbf)
py="$here/.venv-precompute/Scripts/python.exe"; [ -x "$py" ] || py="$here/.venv-precompute/bin/python"
cd "$here/data-pipeline"
timeout 14400 "$py" -m pipeline.ladder.light --workers "${CORELOG_LIGHT_WORKERS:-4}"   # each worker imports torch: about 1.5 GB of commit
timeout 14400 "$py" -m pipeline.ladder.classical features --dino --workers "${CORELOG_FEATURE_WORKERS:-12}"
for m in "${methods[@]}"; do
  echo "== $m select $(date -Is)"
  timeout 21600 "$py" -m pipeline.ladder.classical select --method "$m"
  echo "== $m runs $(date -Is)"
  timeout 43200 "$py" -m pipeline.ladder.classical runs --method "$m"
done
echo "== done $(date -Is)"
