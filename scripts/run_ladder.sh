#!/usr/bin/env bash
# Run the fine-tuned families of the ladder (BL-006) in sequence on the workstation GPU: per family, the learning-rate
# selection, then every run. Resumable: a run whose manifest exists is skipped. Never in CI (ADR-0074).
# Usage: scripts/run_ladder.sh <training root> <data root> <models root> [family ...]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
export CORELOG_TRAINING="$1" CORELOG_DATA="$2" CORELOG_MODELS="$3"
export PYTHONUNBUFFERED=1 CORELOG_DCID_CACHE="$2/dcid/study" HF_HOME="$3/hf" TORCH_HOME="$3/torch" HF_HUB_DISABLE_SYMLINKS_WARNING=1
shift 3
families=("$@")
[ ${#families[@]} -eq 0 ] && families=(resnet50 mobilenetv3_large efficientnet_b0 convnext_tiny dinov2_vits14_lora)
py="$here/.venv-precompute/Scripts/python.exe"; [ -x "$py" ] || py="$here/.venv-precompute/bin/python"
cd "$here/data-pipeline"
for f in "${families[@]}"; do
  echo "== $f select $(date -Is)"
  timeout 21600 "$py" -m pipeline.ladder.train select --family "$f"
  echo "== $f runs $(date -Is)"
  timeout 86400 "$py" -m pipeline.ladder.train runs --family "$f"
done
echo "== done $(date -Is)"
