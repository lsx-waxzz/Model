#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}/../.."
run_dir="${RUN_DIR:-logs/HilbertSVDMultiscale_main}"
cli_args=("$@")
for ((i=0; i<${#cli_args[@]}; i++)); do
  if [[ "${cli_args[i]}" == --run-dir && $((i+1)) -lt ${#cli_args[@]} ]]; then
    run_dir="${cli_args[i+1]}"
  elif [[ "${cli_args[i]}" == --run-dir=* ]]; then
    run_dir="${cli_args[i]#--run-dir=}"
  fi
done
scheduler=scripts/search_hilbert_multiscale.py
if [[ -f "$run_dir/execution_plan.json" ]]; then
  scheduler=scripts/resume_hilbert_multiscale.py
fi
exec "${PYTHON:-python}" -u scripts/live_hilbert_multiscale_best.py --launch \
  "${PYTHON:-python}" -u "$scheduler" \
  --run-dir "$run_dir" \
  --gpus "${GPU_IDS:-0}" --jobs-per-gpu "${JOBS_PER_GPU:-2}" "$@"
