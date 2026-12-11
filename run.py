import argparse
from utils.hilbert_runtime import parse_bool, redirect_experiment_output, configure_device
import os
import torch
import torch.backends
from utils.print_args import print_args
from utils.experiment_setting import make_setting
from utils.experiment_output import prepare_output_dirs
import random
import numpy as np

if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='Time-series forecasting')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        choices=['long_term_forecast', 'short_term_forecast', 'zero_shot_forecast'], help='forecasting task')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # HilbertSVD: fixed training-calibrated shared phase subspace
    parser.add_argument('--phase_energy', type=float, default=0.9,
                        help='HilbertSVD: cumulative squared singular-value energy in (0, 1]')
    parser.add_argument('--phase_rank_init', type=float, default=0.0,
                        help='Learnable variant: initial continuous rank; 0 derives it from phase_energy')
    parser.add_argument('--phase_energy_temperature', type=float, default=0.05)
    parser.add_argument('--phase_rank_temperature', type=float, default=1.0)
    parser.add_argument('--phase_init_samples', type=int, default=64,
                        help='Compatibility option (ignored); both Hilbert models use ALL training windows')
    parser.add_argument('--phase_init_batch_size', type=int, default=64,
                        help='HilbertSVD: windows per initialization batch; all training windows are always used')
    parser.add_argument('--hilbert_depth', type=int, default=2)
    parser.add_argument('--hilbert_scales', type=int, nargs='+', default=[1, 4, 16])
    parser.add_argument('--hilbert_trend_kernel', type=int, default=25)
    parser.add_argument('--phase_strength', type=float, default=0.3)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--grad_clip', type=float, default=0.0)
    parser.add_argument('--random_seed', type=int, default=2021)
    parser.add_argument('--torch_threads', type=int, default=0, help='CPU threads; 0 keeps PyTorch default')
    parser.add_argument('--search', action='store_true', help='Validation-only random hyperparameter search')
    parser.add_argument('--search_trials', type=int, default=8)
    parser.add_argument('--search_space', type=str, default=None, help='Optional JSON search space')
    parser.add_argument('--search_dir', type=str, default='./search_results')
    parser.add_argument('--search_no_resume', action='store_true')
    parser.add_argument('--search_dry_run', action='store_true', help='Print trials without training')
    parser.add_argument('--skip_test', action='store_true', help='Train/validate only; do not load test data')
    parser.add_argument('--metrics_only', action='store_true',
                        help='Stream test metrics without prediction arrays; plots opt in via --stream_test_plot_count (no DTW)')
    parser.add_argument('--stream_test_plot_count', type=int, default=0,
                        help='With --metrics_only, also save this many evenly spaced forecast plots')

    # Multiscale v1 (paired main search: scripts/search_hilbert_multiscale.py)
    parser.add_argument('--ema_scales', type=int, default=4)
    parser.add_argument('--ema_betas', type=float, nargs='+')
    parser.add_argument('--use_svd', type=parse_bool, default=True)
    parser.add_argument('--use_cross_scale', type=parse_bool, default=True)
    parser.add_argument('--joint_chunk_size', type=int, default=32)
    parser.add_argument('--basis_cache_dir', default='./checkpoints/hilbert_multiscale_basis')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume_save_steps', type=int, default=100)

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=parse_bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    parser.add_argument('--log_dir', type=str, default='./logs', help='File-only Hilbert experiment logs')
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--test_results_dir', type=str, default='./test_results')
    parser.add_argument('--new_output', action='store_true',
                        help='Save artifacts in new unique directories for each invocation')

    args = parser.parse_args()
    prepare_output_dirs(args)
    if args.model in ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate', 'HilbertSVDDirect', 'HilbertSVDDirectNoGate', 'HilbertSVDDirectFixedGate', 'HilbertSVDDirectLearnable'):
        redirect_experiment_output(args)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    configure_device(args)

    print('Args in experiment:')
    print_args(args)

    if args.model in ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate'):
        from exp.exp_hilbert_multiscale import Exp_Hilbert_Multiscale as Exp
    elif args.task_name == 'long_term_forecast':
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast as Exp
    elif args.task_name == 'short_term_forecast':
        from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast as Exp
    elif args.task_name == 'zero_shot_forecast':
        from exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast as Exp
    else:
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast as Exp

    if args.search:
        if args.task_name != 'long_term_forecast' or args.model not in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate'):
            parser.error('--search supports HilbertSVDDirect/HilbertSVDDirectNoGate long-term forecasting')
        from utils.hilbert_search import run_search
        run_search(args, Exp)
        raise SystemExit(0)

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = make_setting(args, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            if not args.skip_test:
                print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.test(setting)
            if args.device.type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.device.type == 'cuda':
                torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = make_setting(args, ii)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.device.type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.device.type == 'cuda':
            torch.cuda.empty_cache()
