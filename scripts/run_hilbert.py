"""Cross-platform launcher. All training/search still runs through run.py."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    'ETTh1': ('ETT-small', 'ETTh1.csv', 'ETTh1', 7, 'h', 96, 64),
    'ETTh2': ('ETT-small', 'ETTh2.csv', 'ETTh2', 7, 'h', 96, 64),
    'ETTm1': ('ETT-small', 'ETTm1.csv', 'ETTm1', 7, '15min', 96, 64),
    'ETTm2': ('ETT-small', 'ETTm2.csv', 'ETTm2', 7, '15min', 96, 64),
    'Electricity': ('electricity', 'electricity.csv', 'custom', 321, 'h', 96, 16),
    'Exchange': ('exchange_rate', 'exchange_rate.csv', 'custom', 8, 'd', 96, 64),
    'Traffic': ('traffic', 'traffic.csv', 'custom', 862, 'h', 96, 8),
    'Weather': ('weather', 'weather.csv', 'custom', 21, '10min', 96, 32),
    'ILI': ('illness', 'national_illness.csv', 'custom', 7, 'w', 36, 32),
    'NN5': ('NN5', 'nn5.csv', 'custom', 111, 'd', 36, 32),
    'US_Birth': ('US_Birth', 'us_births.csv', 'custom', 1, 'd', 96, 64),
    'ZafNoo': ('ZafNoo', 'ZafNoo.csv', 'custom', 11, '30min', 96, 32),
    'Wind': ('Wind', 'Wind.csv', 'custom', 7, '15min', 96, 64),
    'Solar': ('Solar', 'Solar.csv', 'custom', 137, '10min', 96, 16),
}
DATASET_TARGETS = {
    'NN5': 'T111',
    'US_Birth': 'channel_1',
    'ZafNoo': 'ZAF_NOO_E3_IRR_Mdo_Jt_2',
    'Wind': 'target',
    'Solar': 'channel_137',
}
DATASET_HORIZONS = {
    'ILI': [24, 36, 48, 60],
    'NN5': [24, 36, 48, 60],
}


def build_commands(dataset, horizons=None, search=False, test=False, overrides=(), env=None):
    env = os.environ if env is None else env
    directory, filename, loader, channels, frequency, default_length, batch = DATASETS[dataset]
    default_horizons = DATASET_HORIZONS.get(dataset, [96, 192, 336, 720])
    horizons = horizons or [int(x) for x in env.get(
        'PRED_LENS', ' '.join(str(h) for h in default_horizons)).split()]
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError('Prediction lengths must be positive')
    search = search or env.get('AUTO_SEARCH') == '1'
    commands = []
    for horizon in horizons:
        seq_len = int(env.get('SEQ_LEN', default_length))
        options = dict(
            task_name='long_term_forecast', is_training=0 if test else env.get('IS_TRAINING', '1'),
            model=env.get('MODEL', 'HilbertSVDDirect'), model_id=f'{dataset}_{seq_len}_{horizon}',
            root_path=env.get('ROOT_PATH', f'./dataset/{directory}/'), data_path=env.get('DATA_PATH', filename),
            data=loader, features='M', target=env.get('TARGET', DATASET_TARGETS.get(dataset, 'OT')),
            freq=frequency, seq_len=seq_len,
            label_len=env.get('LABEL_LEN', min(default_length // 2, seq_len)), pred_len=horizon,
            enc_in=channels, dec_in=channels, c_out=channels,
            d_model=env.get('D_MODEL', 64), dropout=env.get('DROPOUT', 0.1),
            phase_energy=env.get('PHASE_ENERGY', 0.9), phase_init_samples=env.get('PHASE_INIT_SAMPLES', 64),
            phase_init_batch_size=env.get('PHASE_INIT_BATCH_SIZE', batch),
            batch_size=env.get('BATCH_SIZE', batch), learning_rate=env.get('LEARNING_RATE', 0.001),
            weight_decay=env.get('WEIGHT_DECAY', 0.0), grad_clip=env.get('GRAD_CLIP', 1.0),
            train_epochs=env.get('TRAIN_EPOCHS', 50), patience=env.get('PATIENCE', 10),
            lradj=env.get('LRADJ', 'cosine'), num_workers=env.get('NUM_WORKERS', 0),
            random_seed=env.get('RANDOM_SEED', 2021), torch_threads=env.get('TORCH_THREADS', 2),
            checkpoints=env.get('CHECKPOINTS', './checkpoints/hilbert_svd_direct/'),
            use_gpu=env.get('USE_GPU', 'true'), gpu=env.get('GPU', 0),
            log_dir=env.get('LOG_DIR', './logs'),
            des=env.get('DES', 'direct_phase_prediction'), itr=1)
        command = [sys.executable, '-u', str(ROOT / 'run.py')]
        for key, value in options.items():
            command += ['--' + key, str(value)]
        if search:
            command += ['--search', '--search_trials', env.get('SEARCH_TRIALS', '8'),
                        '--search_dir', env.get('SEARCH_DIR', './search_results')]
            if env.get('SEARCH_SPACE'):
                command += ['--search_space', env['SEARCH_SPACE']]
        command += list(overrides)
        commands.append(command)
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--pred_lens', nargs='+', type=int)
    parser.add_argument('--search', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='Print run.py commands as JSON')
    parser.add_argument('--ignore_env', action='store_true', help='Use explicit presets/CLI rather than ambient experiment variables')
    args, overrides = parser.parse_known_args()
    commands = build_commands(args.dataset, args.pred_lens, args.search, args.test, overrides,
                              env={} if args.ignore_env else None)
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
