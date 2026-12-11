"""Validate Wind and convert Solar's long table to a forecasting-wide CSV."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def validate_wide(frame, frequency):
    if 'date' not in frame or len(frame) < 2:
        raise ValueError('Expected a date column and at least two rows')
    dates = pd.to_datetime(frame['date'], errors='raise')
    if dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError('Dates must be valid, unique and ascending')
    if not (dates.diff().iloc[1:] == pd.Timedelta(frequency)).all():
        raise ValueError('Unexpected time gaps; no automatic interpolation is performed')
    values = frame.drop(columns='date').apply(pd.to_numeric, errors='raise')
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError('Missing or infinite measurements; resolve explicitly before training')
    return dict(rows=len(frame), channels=values.shape[1], frequency=frequency,
                first_date=str(dates.iloc[0]), last_date=str(dates.iloc[-1]),
                missing=0, duplicate_dates=0)


def solar_to_wide(frame):
    if set(frame.columns) != {'date', 'data', 'cols'}:
        raise ValueError('Solar long input must contain date,data,cols')
    if frame['cols'].isna().any():
        raise ValueError('Missing Solar channel name')
    # Input timestamps share a fixed -01:00 offset. Keep their local clock
    # when removing the timezone, so calendar features retain the source hour.
    dates = pd.to_datetime(frame['date'], errors='raise')
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    frame = frame.assign(date=dates, data=pd.to_numeric(frame['data'], errors='raise'))
    if frame.duplicated(['date', 'cols']).any():
        raise ValueError('Duplicate (date, channel) pairs; refusing to aggregate silently')
    wide = frame.pivot(index='date', columns='cols', values='data').sort_index()

    def channel_order(name):
        match = re.fullmatch(r'channel_(\d+)', str(name))
        return (0, int(match[1])) if match else (1, str(name))

    wide = wide.reindex(columns=sorted(wide.columns, key=channel_order)).reset_index()
    wide.columns.name = None
    validate_wide(wide, '10min')
    return wide


def prepare(data_root):
    data_root = Path(data_root).resolve()
    wind_path = data_root / 'Wind' / 'Wind.csv'
    solar_path = data_root / 'Solar' / 'Solar.csv'
    wind = validate_wide(pd.read_csv(wind_path), '15min')
    print('Wind:', wind, flush=True)
    header = pd.read_csv(solar_path, nrows=0)
    converted = set(header.columns) == {'date', 'data', 'cols'}
    if converted:
        print('Converting Solar long table; preserving all channel measurements...', flush=True)
        raw = pd.read_csv(solar_path, dtype={'cols': 'category'})
        raw_rows = len(raw)
        wide = solar_to_wide(raw)
        del raw
        backup = solar_path.with_name('Solar_raw.csv')
        temporary = solar_path.with_name('Solar_wide.tmp.csv')
        # All file operations are confined to this explicitly selected folder.
        for path in (solar_path, backup, temporary):
            if path.resolve().parent != (data_root / 'Solar').resolve():
                raise ValueError('Solar output path escaped its dataset directory')
        if backup.exists() or temporary.exists():
            raise FileExistsError('Solar backup/temporary output already exists; inspect before conversion')
        wide.to_csv(temporary, index=False, date_format='%Y-%m-%d %H:%M:%S')
        solar = validate_wide(pd.read_csv(temporary), '10min')
        if solar['rows'] * solar['channels'] != raw_rows:
            raise ValueError('Converted measurement count differs from source')
        solar_path.rename(backup)
        try:
            temporary.rename(solar_path)
        except OSError:
            backup.rename(solar_path)
            raise
        solar.update(source_rows=raw_rows, raw_backup=str(backup),
                     timezone_handling='Removed fixed offset while preserving local clock; no resampling')
    else:
        solar = validate_wide(pd.read_csv(solar_path), '10min')
    print('Solar:', solar, flush=True)
    report = dict(Wind=wind, Solar=solar)
    report_path = data_root / 'Solar' / 'preparation_report.json'
    if converted or not report_path.exists():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=ROOT / 'dataset')
    prepare(parser.parse_args().data_root)
