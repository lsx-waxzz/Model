"""Forecasting-only dataset registry."""
from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour, 'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute, 'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
}


def data_provider(args, flag):
    if args.task_name != 'long_term_forecast':
        raise ValueError('Only long_term_forecast is supported')
    dataset = data_dict[args.data](
        args=args, root_path=args.root_path, data_path=args.data_path, flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len], features=args.features,
        target=args.target, timeenc=int(args.embed == 'timeF'), freq=args.freq,
        seasonal_patterns=args.seasonal_patterns)
    if len(dataset) < 1:
        raise ValueError(f'{flag} split is too short for L={args.seq_len}, H={args.pred_len}')
    print(flag, len(dataset), flush=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=flag.lower() == 'train',
                        num_workers=args.num_workers, drop_last=False)
    return dataset, loader
