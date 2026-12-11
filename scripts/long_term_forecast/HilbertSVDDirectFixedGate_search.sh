#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${script_dir}/../.."
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
exec "${PYTHON:-python}" -u scripts/search_hilbert_fixed_gate.py \
  --trials "${SEARCH_TRIALS:-32}" \
  --trial-batch-size "${TRIAL_BATCH_SIZE:-4}" \
  --parallel "${PARALLEL:-5}" \
  --gpu "${GPU:-0}" \
  "$@"
