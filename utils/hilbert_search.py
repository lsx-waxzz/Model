"""Reproducible, resumable search selected only by validation MSE.

Trials use the normal Exp_Long_Term_Forecast.train method. Test data is loaded
only by the winning model after all candidates have been ranked.
"""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shlex
import sys
import time
import traceback

import numpy as np
import torch

from utils.experiment_setting import config_digest, make_setting


ROOT = Path(__file__).resolve().parents[1]
SEARCH_KEYS = {'seq_len', 'd_model', 'learning_rate', 'dropout', 'weight_decay',
               'phase_strength', 'phase_energy', 'hilbert_depth',
               'hilbert_trend_kernel', 'batch_size'}
INTEGER_KEYS = {'seq_len', 'd_model', 'hilbert_depth', 'hilbert_trend_kernel', 'batch_size'}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def search_space(args):
    if args.search_space:
        space = json.loads(Path(args.search_space).read_text(encoding='utf-8-sig'))
    else:
        lengths = [96, 192, 336] if args.seq_len == 96 else [args.seq_len, 2 * args.seq_len]
        space = dict(seq_len=lengths, d_model=[32, 64, 128], learning_rate=[0.0003, 0.001],
                     dropout=[0.0, 0.1, 0.2], weight_decay=[0.0, 0.0001])
    if not isinstance(space, dict) or not space or set(space) - SEARCH_KEYS:
        raise ValueError('Search space must be a nonempty JSON object using keys: ' + ', '.join(sorted(SEARCH_KEYS)))
    if args.model in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate') and set(space) & {'phase_strength', 'hilbert_depth', 'hilbert_trend_kernel'}:
        raise ValueError('HilbertSVD does not use Plus-only parameters; search active parameters such as d_model or learning_rate instead')
    for key, values in space.items():
        if not isinstance(values, list) or not values:
            raise ValueError('Search values for {} must be a nonempty list'.format(key))
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Search values must be finite numbers: {}'.format(key))
            if key in INTEGER_KEYS and (not isinstance(value, int) or value < 1):
                raise ValueError('{} must contain positive integers'.format(key))
            minimum_length = 3
            if key == 'seq_len' and value < minimum_length:
                raise ValueError('seq_len must accommodate the pooling scales')
            if key in ('dropout', 'weight_decay') and value < 0:
                raise ValueError('{} cannot be negative'.format(key))
            if key == 'dropout' and value >= 1:
                raise ValueError('dropout must be less than 1')
            if key == 'learning_rate' and value <= 0:
                raise ValueError('learning_rate must be positive')
            if key == 'phase_strength' and not 0 < value < 1:
                raise ValueError('{} must be in (0, 1)'.format(key))
            if key == 'phase_energy' and not 0.9 <= value <= 1:
                raise ValueError('phase_energy search must preserve at least 90% energy')
            if key == 'hilbert_trend_kernel' and value % 2 == 0:
                raise ValueError('hilbert_trend_kernel must be odd')
    return space


def plan_trials(args, space):
    if args.search_trials < 1:
        raise ValueError('search_trials must be positive')
    keys = sorted(space)
    size = math.prod(len(space[key]) for key in keys)
    if size > 100000:
        raise ValueError('Search grid exceeds 100000 combinations; reduce the supplied space')
    candidates = [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]
    random.Random(args.random_seed).shuffle(candidates)
    initial = {key: getattr(args, key) if getattr(args, key) in space[key] else space[key][0] for key in keys}
    candidates = [initial] + [p for p in candidates if p != initial]
    # Deduplicate custom spaces too, so repeated entries do not spend budget.
    unique = {json.dumps(p, sort_keys=True): p for p in candidates}
    return list(unique.values())[:args.search_trials]


def study_fingerprint(args, space):
    digest = hashlib.sha256(config_digest(args).encode())
    digest.update(json.dumps(space, sort_keys=True).encode())
    digest.update(str(args.search_trials).encode())
    for name in ('models/' + args.model + '.py', 'utils/hilbert_runtime.py',
                 'exp/exp_long_term_forecasting.py', 'data_provider/data_factory.py',
                 'data_provider/data_loader.py', 'utils/tools.py', 'utils/experiment_setting.py',
                 'utils/hilbert_search.py', 'run.py'):
        digest.update((ROOT / name).read_bytes())
    data = (Path(args.root_path) / args.data_path).resolve()
    digest.update(str(data).encode())
    if data.exists():
        digest.update(str((data.stat().st_size, data.stat().st_mtime_ns)).encode())
    return digest.hexdigest()[:12]


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.log.flush()


def trial_args(base, parameters, index, fingerprint):
    args = deepcopy(base)
    for key, value in parameters.items():
        setattr(args, key, value)
    args.label_len = min(base.label_len, args.seq_len)
    args.search = False
    args.itr = 1
    args.des = '{}_search_{}_t{:02d}'.format(base.des, fingerprint, index)
    return args


def replay_command(args, training):
    keys = ('task_name', 'model_id', 'model', 'data', 'root_path', 'data_path',
            'features', 'target', 'freq', 'seq_len', 'label_len', 'pred_len',
            'enc_in', 'dec_in', 'c_out', 'd_model', 'dropout', 'phase_energy',
            'phase_init_samples', 'phase_init_batch_size', 'hilbert_depth', 'hilbert_trend_kernel',
            'phase_strength', 'learning_rate', 'weight_decay', 'grad_clip',
            'batch_size', 'train_epochs', 'patience', 'lradj', 'random_seed',
            'torch_threads', 'num_workers', 'checkpoints', 'des')
    command = [sys.executable, '-u', 'run.py', '--is_training', str(int(training))]
    for key in keys:
        value = getattr(args, key)
        command += ['--' + key, str(value)]
    for key, default in (('use_gpu', True), ('gpu', 0), ('gpu_type', 'cuda'), ('log_dir', './logs')):
        command += ['--' + key, str(getattr(args, key, default))]
    if getattr(args, 'use_multi_gpu', False):
        command += ['--use_multi_gpu', '--devices', args.devices]
    command += ['--hilbert_scales'] + [str(v) for v in args.hilbert_scales]
    if args.use_amp:
        command.append('--use_amp')
    # Other model settings with nondefault values affect setting hashes too.
    for key in ('n_heads', 'e_layers', 'd_layers', 'd_ff', 'expand', 'd_conv',
                'factor', 'embed', 'augmentation_ratio', 'seed', 'extra_tag'):
        # Windows PowerShell 5 drops empty native-command arguments. The
        # parser already defaults extra_tag to '', so omit it in that case.
        if key == 'extra_tag' and not getattr(args, key):
            continue
        command += ['--' + key, str(getattr(args, key))]
    if not args.distil:
        command.append('--distil')
    if args.inverse:
        command.append('--inverse')
    for key in ('jitter', 'scaling', 'permutation', 'randompermutation', 'magwarp',
                'timewarp', 'windowslice', 'windowwarp', 'rotation', 'spawner',
                'dtwwarp', 'shapedtwwarp', 'wdba', 'discdtw', 'discsdtw'):
        if getattr(args, key, False):
            command.append('--' + key)
    return command


def write_replay_scripts(directory, args):
    quote_ps = lambda value: "'" + str(value).replace("'", "''") + "'"
    for mode, training in [('train', True), ('test', False)]:
        command = replay_command(args, training)
        (directory / ('best_' + mode + '.ps1')).write_text(
            'Set-Location -LiteralPath ' + quote_ps(ROOT) + '\n& '
            + ' '.join(map(quote_ps, command)) + '\nif ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n',
            encoding='utf-8-sig')
        (directory / ('best_' + mode + '.sh')).write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\ncd -- ' + shlex.quote(ROOT.as_posix())
            + '\n' + shlex.join([str(v).replace('\\', '/') if i == 0 else str(v)
                                 for i, v in enumerate(command)]) + '\n', encoding='utf-8')


def run_search(args, experiment_class):
    space = search_space(args)
    planned = plan_trials(args, space)
    fingerprint = study_fingerprint(args, space)
    directory = Path(args.search_dir) / '{}_{}_H{}_{}'.format(
        args.model, Path(args.data_path).stem, args.pred_len, fingerprint)
    if args.search_no_resume:
        if not args.is_training:
            raise ValueError('Test-only search cannot use --search_no_resume')
        directory = directory.with_name(directory.name + '_' + str(time.time_ns()))
    print('Search: {} trials, horizon={}, selection=validation MSE'.format(len(planned), args.pred_len))
    print('Search output:', directory)
    if args.search_dry_run:
        print(json.dumps(planned, indent=2))
        return dict(planned=planned, directory=str(directory))
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / 'trials.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['fingerprint'] != fingerprint or manifest['planned'] != planned:
            raise ValueError('Search manifest does not match the requested configuration')
    else:
        manifest = dict(fingerprint=fingerprint, space=space, planned=planned, trials=[])
    by_index = {row['trial']: row for row in manifest['trials']}
    save_json(manifest_path, manifest)
    for index, parameters in enumerate(planned):
        current = trial_args(args, parameters, index, fingerprint)
        setting = make_setting(current)
        checkpoint = Path(current.checkpoints) / setting / 'checkpoint.pth'
        row = by_index.get(index)
        if row and row['status'] == 'complete' and checkpoint.exists():
            print('Reuse trial {}: val={:.7f}'.format(index, row['validation_mse']))
            continue
        if not args.is_training:
            continue
        print('Trial {}/{}: {}'.format(index + 1, len(planned), parameters))
        random.seed(current.random_seed)
        np.random.seed(current.random_seed)
        torch.manual_seed(current.random_seed)
        started = time.perf_counter()
        row = dict(trial=index, parameters=parameters, setting=setting, checkpoint=str(checkpoint))
        experiment = None
        with (directory / 'trial_{:02d}.log'.format(index)).open('w', encoding='utf-8') as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                try:
                    experiment = experiment_class(current)
                    experiment.train(setting)
                    summary = experiment.training_summary
                    score = float(summary['best_validation_loss'])
                    if not math.isfinite(score):
                        raise ValueError('Validation score is not finite')
                    row.update(status='complete', validation_mse=score,
                               best_epoch=summary['best_epoch'], epochs=summary['epochs_completed'])
                except Exception as error:
                    row.update(status='failed', error='{}: {}'.format(type(error).__name__, error))
                    traceback.print_exc()
        row['seconds'] = time.perf_counter() - started
        by_index[index] = row
        manifest['trials'] = [by_index[i] for i in sorted(by_index)]
        save_json(manifest_path, manifest)
        del experiment
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    completed = [r for r in by_index.values()
                 if r['status'] == 'complete' and Path(r['checkpoint']).exists()]
    if not completed:
        raise RuntimeError('No completed search trials with a checkpoint; see trial logs in ' + str(directory))
    winner = min(completed, key=lambda r: (r['validation_mse'], r['trial']))
    winning_args = trial_args(args, winner['parameters'], winner['trial'], fingerprint)
    result = dict(winner, selection_metric='validation MSE only', args=vars(winning_args),
                  completed_trials=len(completed), requested_trials=len(planned))
    save_json(directory / 'best.json', result)
    write_replay_scripts(directory, winning_args)
    print('Best trial {}: validation MSE={:.7f}, params={}'.format(
        winner['trial'], winner['validation_mse'], winner['parameters']))
    if not args.skip_test:
        # No candidate except this validation-selected winner accesses test data.
        experiment = experiment_class(winning_args)
        with (directory / 'best_test.log').open('w', encoding='utf-8') as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                experiment.test(winner['setting'], test=1)
        metrics_path = ROOT / 'results' / winner['setting'] / 'metrics.npy'
        values = np.load(metrics_path)
        result['test_metrics'] = dict(zip(['mae', 'mse', 'rmse', 'mape', 'mspe'], values.tolist()))
        result['test_metrics_path'] = str(metrics_path)
        save_json(directory / 'best.json', result)
    return result
