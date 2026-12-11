#!/usr/bin/env bash
# Run energy_init=0.8 then 0.9, each with the same six-worker experiment grid.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
child_pid=""
stop_sweep() {
  trap - INT TERM
  if [[ -n "$child_pid" ]]; then
    kill -TERM "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  exit 130
}
trap stop_sweep INT TERM
status=0
for energy in 0.8 0.9; do
  echo "Starting energy_init=${energy}"
  bash "${script_dir}/HilbertSVDDirectLearnable.sh" "$@" --phase-energy "$energy" &
  child_pid=$!
  if wait "$child_pid"; then
    echo "Completed energy_init=${energy}"
  else
    echo "Some jobs failed for energy_init=${energy}; see this run's summary."
    status=1
  fi
  child_pid=""
done
exit "$status"
