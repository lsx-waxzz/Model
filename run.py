"""Train or evaluate one HilbertSVDMultiscale configuration."""
import argparse
import random

import numpy as np
import torch

from exp.exp_basic import MODELS
from exp.exp_hilbert_multiscale import Exp_Hilbert_Multiscale
from exp.exp_hilbert_no_history import Exp_Hilbert_NoHistory
from utils.experiment_output import prepare_output_dirs
from utils.experiment_setting import make_setting
from utils.hilbert_runtime import parse_bool, redirect_experiment_output


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default=MODELS[0])
    parser.add_argument('--model_id', default='test')
    parser.add_argument('--task_name', choices=['long_term_forecast'], default='long_term_forecast')
    parser.add_argument('--is_training', type=int, choices=[0, 1], default=1)
    parser.add_argument('--skip_test', action='store_true')
    parser.add_argument('--data', choices=['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'custom'], default='ETTh1')
    parser.add_argument('--root_path', default='./dataset/ETT-small/')
    parser.add_argument('--data_path', default='ETTh1.csv')
    parser.add_argument('--target', default='OT')
    parser.add_argument('--freq', default='h')
    parser.add_argument('--features', choices=['M'], default='M')
    parser.add_argument('--embed', default='timeF')
    parser.add_argument('--inverse', action='store_true')
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)

    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--phase_energy', type=float, default=.9)
    parser.add_argument('--phase_init_batch_size', type=int, default=64)
    parser.add_argument('--ema_scales', type=int, default=4)
    parser.add_argument('--ema_betas', type=float, nargs='+')
    parser.add_argument('--use_svd', type=parse_bool, default=True)
    parser.add_argument('--use_cross_scale', type=parse_bool, default=True)
    parser.add_argument('--joint_chunk_size', type=int, default=32)

    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=.0001)
    parser.add_argument('--lradj', choices=['type1', 'type2', 'type3', 'cosine'], default='type1')
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--grad_clip', type=float, default=0.)
    parser.add_argument('--random_seed', type=int, default=2021)
    parser.add_argument('--des', default='test')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--torch_threads', type=int, default=2)
    parser.add_argument('--use_gpu', type=parse_bool, default=True)
    parser.add_argument('--gpu_type', choices=['cuda', 'mps'], default='cuda')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume_save_steps', type=int, default=100)
    parser.add_argument('--checkpoints', default='./checkpoints/')
    parser.add_argument('--basis_cache_dir', default='./checkpoints/hilbert_multiscale_basis')
    parser.add_argument('--log_dir', default='./logs')
    parser.add_argument('--results_dir', default='./results')
    parser.add_argument('--test_results_dir', default='./test_results')
    parser.add_argument('--stream_test_plot_count', type=int, default=0)
    parser.add_argument('--new_output', action='store_true')
    parser.set_defaults(use_multi_gpu=False, use_amp=False, augmentation_ratio=0, seasonal_patterns=None)
    return parser.parse_args()


def main():
    args = parse_args()
    prepare_output_dirs(args)
    redirect_experiment_output(args)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    experiment = Exp_Hilbert_NoHistory if 'NoHistory' in args.model else Exp_Hilbert_Multiscale
    for i in range(args.itr if args.is_training else 1):
        setting = make_setting(args, i)
        print(setting, vars(args), flush=True)
        exp = experiment(args)
        if args.is_training:
            exp.train(setting)
            if not args.skip_test:
                exp.test(setting)
        else:
            exp.test(setting, test=1)


if __name__ == '__main__':
    main()
