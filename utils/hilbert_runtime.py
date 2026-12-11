"""Device selection and file-only logging for Hilbert experiment entry points."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import torch


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ('true', '1', 'yes', 'on'):
        return True
    if normalized in ('false', '0', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError('Expected true/false or 1/0')


def configure_device(args):
    use_gpu = parse_bool(getattr(args, 'use_gpu', True))
    gpu_type = getattr(args, 'gpu_type', 'cuda')
    device_ids = []
    if use_gpu and gpu_type == 'cuda' and torch.cuda.is_available():
        if getattr(args, 'use_multi_gpu', False):
            device_ids = [int(part.strip()) for part in args.devices.split(',')]
        else:
            device_ids = [int(getattr(args, 'gpu', 0))]
        count = torch.cuda.device_count()
        if not device_ids or len(set(device_ids)) != len(device_ids) or any(
                index < 0 or index >= count for index in device_ids):
            raise ValueError('GPU indices must be distinct and within [0, {})'.format(count))
        args.gpu = device_ids[0]
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda:{}'.format(args.gpu))
    elif use_gpu and gpu_type == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    args.device = device
    args.use_gpu = device.type != 'cpu'
    args.device_ids = device_ids
    if device.type != 'cuda':
        args.use_multi_gpu = False
        args.use_amp = False
    print('Using device: {}'.format(device), flush=True)
    return device


def redirect_experiment_output(args):
    """Redirect Python and file-descriptor stdout/stderr, including tracebacks."""
    def safe_name(value):
        return re.sub(r'[^A-Za-z0-9_.-]', '_', str(value)) or 'experiment'

    dataset = safe_name(Path(args.data_path).stem)
    directory = Path(getattr(args, 'log_dir', './logs')) / safe_name(args.model) / dataset
    directory.mkdir(parents=True, exist_ok=True)
    if args.model in ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate'):
        path = directory / '{}_L{}_H{}_lr{:g}_d{}_drop{:g}_seed{}_{}.log'.format(
            dataset, args.seq_len, args.pred_len, args.learning_rate, args.d_model, args.dropout,
            getattr(args, 'random_seed', 2021), 'train' if args.is_training else 'test')
    else:
        path = directory / '{}_{}_{}.log'.format(dataset, args.seq_len, args.pred_len)
    # Colorama may have been initialized by an earlier import. Its exit
    # callback retains orig_stdout, so replacing sys.stdout alone is not enough.
    colorama = sys.modules.get('colorama')
    if colorama is not None:
        colorama.deinit()
    sys.stdout.flush()
    sys.stderr.flush()
    with path.open('ab' if getattr(args, 'resume', False) else 'wb', buffering=0) as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
    # Rebuild the Python streams as regular files. On Windows, reconfiguring
    # the original _WindowsConsoleIO wrapper after dup2 can retain a closed
    # console handle and fail with WinError 6 (including "lost sys.stderr").
    # Keep descriptors 1/2 open for native writes and interpreter shutdown.
    sys.stdout = open(1, 'w', encoding='utf-8', errors='backslashreplace',
                      buffering=1, closefd=False)
    sys.stderr = open(2, 'w', encoding='utf-8', errors='backslashreplace',
                      buffering=1, closefd=False)
    if colorama is not None:
        # Public init rebinds orig_stdout/orig_stderr and the exit reset to
        # the new files; ANSI stripping also keeps the log plain text.
        colorama.init(convert=False, strip=True, autoreset=False)
    print('Python executable: ' + sys.executable)
    print('PyTorch: ' + torch.__version__)
    print('Requested configuration: ' + json.dumps(vars(args), ensure_ascii=False, default=str))
    return path
