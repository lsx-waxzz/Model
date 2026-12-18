"""Stable checkpoint names for Multiscale runs."""

import hashlib
import json
from pathlib import Path
import re


def config_digest(args):
    keys = {'task_name', 'model_id', 'model', 'data', 'root_path', 'data_path',
            'features', 'target', 'freq', 'seq_len', 'label_len', 'pred_len',
            'enc_in', 'd_model', 'dropout', 'phase_energy', 'weight_decay', 'grad_clip',
            'random_seed', 'learning_rate', 'batch_size', 'train_epochs', 'patience',
            'lradj', 'des', 'embed'}
    config = {k: v for k, v in vars(args).items() if k in keys}
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def make_setting(args, iteration=0):
    name = re.sub(r'[^A-Za-z0-9_-]', '_', Path(args.data_path).stem)
    extra = {key: getattr(args, key, None) for key in
             ('ema_scales', 'ema_betas', 'use_svd', 'use_cross_scale')}
    digest = hashlib.sha256((config_digest(args) + json.dumps(extra, sort_keys=True)).encode()).hexdigest()[:10]
    return '{}_L{}_H{}_{}_lr{:g}_d{}_drop{:g}_seed{}_{}_{}'.format(
        name, args.seq_len, args.pred_len, args.model, args.learning_rate, args.d_model,
        args.dropout, args.random_seed, digest, iteration)
