#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}/../.."
exec "${PYTHON:-python}" -u scripts/run_hilbert_multiscale_ablations.py \
  --main-run-dir "${MAIN_RUN_DIR:-logs/HilbertSVDMultiscale_main}" \
  --run-dir "${ABLATION_RUN_DIR:-logs/HilbertSVDMultiscale_ablation}" \
  --gpus "${GPU_IDS:-0,1}" --jobs-per-gpu "${JOBS_PER_GPU:-6}" "$@"
