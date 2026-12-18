"""Local CSV presets shared by training and diagnostics."""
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
