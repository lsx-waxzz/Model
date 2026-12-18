"""Allocate separate artifact directories without changing checkpoint names."""

from datetime import datetime
from pathlib import Path
import tempfile


def prepare_output_dirs(args):
    if not getattr(args, 'new_output', False):
        return
    log_root = Path(args.log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    prefix = 'energy_{}_{}_'.format(
        args.phase_energy, datetime.now().strftime('%Y%m%d_%H%M%S'))
    # mkdtemp reserves a unique name atomically, including concurrent launches.
    log_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=log_root))
    results_dir = Path(args.results_dir) / log_dir.name
    test_results_dir = Path(args.test_results_dir) / log_dir.name
    # Refuse any unexpected collision before writing experiment artifacts.
    results_dir.mkdir(parents=True, exist_ok=False)
    test_results_dir.mkdir(parents=True, exist_ok=False)
    args.log_dir = str(log_dir)
    args.results_dir = str(results_dir)
    args.test_results_dir = str(test_results_dir)
