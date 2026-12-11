"""Stable checkpoint names; legacy names are kept for existing models."""

import hashlib
import json
from pathlib import Path
import re


def config_digest(args):
    keys = {'task_name', 'model_id', 'model', 'data', 'root_path', 'data_path',
            'features', 'target', 'freq', 'seq_len', 'label_len', 'pred_len',
            'enc_in', 'd_model', 'dropout', 'phase_energy', 'phase_init_samples', 'phase_init_batch_size', 
            'hilbert_depth', 'hilbert_scales', 'hilbert_trend_kernel', 'phase_strength',
            'weight_decay', 'grad_clip', 'random_seed', 'learning_rate', 'batch_size',
            'train_epochs', 'patience', 'lradj', 'use_amp', 'des', 'embed',
            'augmentation_ratio', 'seed', 'extra_tag', 'jitter', 'scaling',
            'permutation', 'randompermutation', 'magwarp', 'timewarp', 'windowslice',
            'windowwarp', 'rotation', 'spawner', 'dtwwarp', 'shapedtwwarp', 'wdba',
            'discdtw', 'discsdtw'}
    config = {k: v for k, v in vars(args).items() if k in keys}
    if getattr(args, 'model', None) in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate', 'HilbertSVDDirectFixedGate', 'HilbertSVDDirectLearnable'):
        config.pop('phase_init_samples', None)  # All training windows are mandatory.
    else:
        config.pop('phase_init_batch_size', None)  # Unused by legacy variants.
    if getattr(args, 'model', None) == 'HilbertSVDDirectLearnable':
        for key in ('phase_rank_init', 'phase_energy_temperature', 'phase_rank_temperature'):
            config[key] = getattr(args, key, None)
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def make_setting(args, iteration=0):
    if args.model in ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate'):
        name = re.sub(r'[^A-Za-z0-9_-]', '_', Path(args.data_path).stem)
        extra = {key: getattr(args, key, None) for key in
                 ('ema_scales', 'ema_betas', 'use_svd', 'use_cross_scale')}
        digest = hashlib.sha256((config_digest(args) + json.dumps(extra, sort_keys=True)).encode()).hexdigest()[:10]
        return '{}_L{}_H{}_{}_lr{:g}_d{}_drop{:g}_seed{}_{}_{}'.format(
            name, args.seq_len, args.pred_len, args.model, args.learning_rate, args.d_model,
            args.dropout, args.random_seed, digest, iteration)
    if args.model in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate', 'HilbertSVDDirectFixedGate', 'HilbertSVDDirectLearnable'):
        name = re.sub(r'[^A-Za-z0-9_-]', '_', args.model_id)[:40]
        source = Path(__file__).resolve().parents[1] / 'models' / (args.model + '.py')
        model_code = source.read_bytes()
        version = hashlib.sha256(model_code).hexdigest()[:6]
        return '{}_{}_L{}_H{}_{}_{}_{}'.format(
            args.model, name, args.seq_len, args.pred_len,
            config_digest(args)[:10], version, iteration)
    return '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
        args.task_name, args.model_id, args.model, args.data, args.features,
        args.seq_len, args.label_len, args.pred_len, args.d_model, args.n_heads,
        args.e_layers, args.d_layers, args.d_ff, args.expand, args.d_conv,
        args.factor, args.embed, args.distil, args.des, iteration)
