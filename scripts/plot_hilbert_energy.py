"""Plot exact training phase singular-value energy for all forecasting datasets.

Uses the same all-window, globally channel-centered calibration as the
HilbertSVDDirect models. No sampling, smoothing, model training or test data is used.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_provider.data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute
from models.HilbertSVDDirect import Model
from scripts.run_hilbert import DATASETS, DATASET_HORIZONS, DATASET_TARGETS

BAR, CURVE, THRESHOLD = '#337DB3', '#D85F36', '#33815C'


def energy_statistics(singular_values, threshold=.9):
    singular = np.asarray(singular_values, dtype=np.float64)
    if singular.ndim != 1 or not len(singular) or not np.isfinite(singular).all() or np.any(singular < 0):
        raise ValueError('Expected finite nonnegative singular values')
    if not 0 < threshold <= 1:
        raise ValueError('Energy threshold must be in (0, 1]')
    singular = np.sort(singular)[::-1]
    # Scaling before squaring avoids overflow without changing energy ratios.
    energy = (singular / singular[0]) ** 2 if singular[0] > 0 else np.zeros_like(singular)
    total = energy.sum()
    fraction = energy / total if total else energy
    cumulative = fraction.cumsum()
    if total:
        cumulative[-1] = 1.
    rank = min(int(np.searchsorted(cumulative, threshold)) + 1, len(singular)) if total else None
    return dict(singular_values=singular.tolist(), energy_fraction=fraction.tolist(),
                cumulative_energy=cumulative.tolist(), rank90=rank,
                top1_energy=float(fraction[0]) if total else None,
                top5_energy=float(fraction[:5].sum()) if total else None,
                retained_energy=float(cumulative[rank - 1]) if rank else None,
                zero_energy=not bool(total))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class SpectrumModel(Model):
    def _store_basis(self, u, singular_values, window_count, phase_mean):
        # Capture float64 eigenvalue-derived singular values before the normal
        # model copies them into float32 checkpoint buffers.
        self.full_precision_spectrum = singular_values.detach().double().cpu().numpy().copy()
        return super()._store_basis(u, singular_values, window_count, phase_mean)


def calibrate(name, data_root, output_dir, batch_size, reuse=False):
    folder, filename, loader_name, channels, frequency, seq_len, _ = DATASETS[name]
    pred_len = DATASET_HORIZONS.get(name, [96])[0]
    source = data_root / folder / filename
    target = DATASET_TARGETS.get(name, 'OT')
    key = dict(dataset=name, seq_len=seq_len, pred_len=pred_len, channels=channels,
               frequency=frequency, target=target, data_path=str(source.resolve()),
               data_sha256=sha256(source), model_source_sha256=sha256(ROOT / 'models/HilbertSVDDirect.py'),
               loader_source_sha256=sha256(ROOT / 'data_provider/data_loader.py'),
               calibration_batch_size=batch_size)
    report_path = output_dir / (name + '_spectrum.json')
    if reuse and report_path.exists():
        saved = json.loads(report_path.read_text(encoding='utf-8'))
        if all(saved.get(k) == v for k, v in key.items()):
            print(name + ': reuse verified spectrum', flush=True)
            return saved
    cls = Dataset_ETT_hour if loader_name in ('ETTh1', 'ETTh2') else (
        Dataset_ETT_minute if loader_name in ('ETTm1', 'ETTm2') else Dataset_Custom)
    cfg = SimpleNamespace(task_name='long_term_forecast', seq_len=seq_len, pred_len=pred_len,
                          enc_in=channels, d_model=8, dropout=0., phase_energy=.9, augmentation_ratio=0)
    data = cls(cfg, str(source.parent), flag='train', size=[seq_len, seq_len // 2, pred_len],
               features='M', data_path=filename, target=target, timeenc=1, freq=frequency)
    if data.data_x.shape[1] != channels or not np.isfinite(data.data_x).all():
        raise ValueError(name + ': unexpected channel count or nonfinite data')
    model = SpectrumModel(cfg).eval()
    count = len(data)
    started = time.monotonic()
    print(f'{name}: calibrating ALL {count} histories, C={channels}, L={seq_len}, H={pred_len}', flush=True)

    def histories():
        report_every = max(1, (count + batch_size - 1) // batch_size // 5)
        for batch_index, start in enumerate(range(0, count, batch_size)):
            stop = min(start + batch_size, count)
            batch = torch.as_tensor(np.stack([data[i][0] for i in range(start, stop)]), dtype=torch.float32)
            yield batch
            if (batch_index + 1) % report_every == 0 or stop == count:
                print(f'  {name}: {stop}/{count} windows ({time.monotonic()-started:.1f}s)', flush=True)

    model.initialize_basis_from_batches(histories())
    stats = energy_statistics(model.full_precision_spectrum)
    if stats['rank90'] is not None and stats['rank90'] != model.rank:
        raise AssertionError('Plot rank differs from the calibrated model')
    report = dict(key, **stats, training_rows=len(data.data_x), training_windows=count,
                  calibration_columns=count * (seq_len - 1), threshold=.9,
                  method='Exact all-training-history phase increments; global channel centering; float64 scatter eigendecomposition',
                  elapsed_seconds=time.monotonic()-started)
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"{name}: r90={stats['rank90']}/{channels}, top1={stats['top1_energy']}, top5={stats['top5_energy']}", flush=True)
    return report


def draw_panel(ax, report, compact=False):
    energy = np.asarray(report['energy_fraction'])
    cumulative = np.asarray(report['cumulative_energy'])
    modes = np.arange(1, len(energy) + 1)
    ax.bar(modes, energy, width=.86, color=BAR, alpha=.9, zorder=2)
    ax.set_xlim(.35, len(energy) + .65)
    ax.set_ylim(0, min(1.05, max(.005, float(energy.max()) * 1.22)))
    ax.set_xlabel('Singular-value index (descending)', fontsize=9 if compact else 11)
    ax.set_ylabel('Individual energy', color=BAR, fontsize=9 if compact else 11)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1 if energy.max() < .1 else 0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=1))
    ax.tick_params(axis='y', colors=BAR, labelsize=8 if compact else 10)
    ax.tick_params(axis='x', labelsize=8 if compact else 10)
    ax.spines['top'].set_visible(False)
    ax.grid(axis='y', color='#DCE3E8', linewidth=.6, zorder=0)
    right = ax.twinx()
    right.plot(modes, cumulative, color=CURVE, linewidth=1.8 if compact else 2.2,
               marker='o' if len(modes) < 15 else None, markersize=3, zorder=4)
    right.set_ylim(0, 1.05)
    right.set_ylabel('Cumulative energy', color=CURVE, fontsize=9 if compact else 11)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.tick_params(axis='y', colors=CURVE, labelsize=8 if compact else 10)
    right.spines['top'].set_visible(False)
    right.axhline(.9, color=THRESHOLD, linestyle='--', linewidth=1.1)
    rank = report['rank90']
    if rank is None:
        annotation = 'Zero centered energy\nRatios / r90 undefined'
    else:
        ax.axvline(rank, color=THRESHOLD, linestyle=':', linewidth=1.2)
        right.scatter([rank], [cumulative[rank-1]], color=THRESHOLD, s=22, zorder=5)
        annotation = f"r90 = {rank}/{len(modes)}\nTop 1: {100*report['top1_energy']:.1f}%\nTop {min(5,len(modes))}: {100*report['top5_energy']:.1f}%"
    right.text(.97, .08, annotation, transform=right.transAxes, ha='right', va='bottom',
               fontsize=9 if compact else 11,
               bbox=dict(facecolor='white', edgecolor='#DCE3E8', alpha=.92, boxstyle='round,pad=.4'))
    ax.set_title(f"{report['dataset']}   |   C={report['channels']}\nL={report['seq_len']}, H={report['pred_len']}",
                 fontsize=11 if compact else 14, fontweight='bold', pad=10)


def legend_items():
    return [Patch(color=BAR, label='Individual energy (left)'),
            Line2D([0], [0], color=CURVE, lw=2, label='Cumulative energy (right)'),
            Line2D([0], [0], color=THRESHOLD, ls='--', label='90% threshold'),
            Line2D([0], [0], color=THRESHOLD, ls=':', label='Minimum rank at 90%')]


def save_figure(fig, stem):
    for suffix in ('.png', '.svg'):
        fig.savefig(stem.with_suffix(suffix), dpi=180, facecolor='white')
    plt.close(fig)


def render(reports, output_dir):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': '#9DAAB5',
                         'text.color': '#233440', 'axes.labelcolor': '#233440'})
    for report in reports:
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.subplots_adjust(left=.11, right=.88, bottom=.2, top=.76)
        draw_panel(ax, report)
        fig.legend(handles=legend_items(), loc='upper center', bbox_to_anchor=(.5, .98),
                   ncol=2, frameon=False, fontsize=10)
        fig.text(.5, .04, 'Training histories only | Globally centered phase increments\nEnergy = sigma squared / sum of squared singular values',
                 ha='center', fontsize=9, color='#52636E')
        save_figure(fig, output_dir / (report['dataset'] + '_energy'))
    columns = min(4, len(reports))
    rows = (len(reports) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5.8*columns, 4.1*rows+1.2), squeeze=False)
    fig.subplots_adjust(left=.045, right=.955, bottom=.06, top=.86, wspace=.65, hspace=.65)
    for ax, report in zip(axes.flat, reports):
        draw_panel(ax, report, compact=True)
    for ax in list(axes.flat)[len(reports):]:
        ax.set_visible(False)
    fig.suptitle('Training phase singular-value energy spectra', fontsize=22, fontweight='bold', y=.98)
    fig.text(.5, .951, 'All training windows; exact centered scatter; shared calibration method for all four Hilbert models',
             ha='center', fontsize=12)
    fig.legend(handles=legend_items(), loc='upper center', bbox_to_anchor=(.5,.931), ncol=4, frameon=False, fontsize=11)
    fig.text(.5, .018, 'Bars: individual energy fractions. Line: cumulative energy. r90: minimum number of modes retaining at least 90%.\nEach dataset uses its preset input length and shortest forecast horizon; US_Birth has only one channel.',
             ha='center', fontsize=10, color='#52636E')
    save_figure(fig, output_dir / 'all_datasets_energy')


def export_tables(reports, output_dir):
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        keys = ['dataset','channels','seq_len','pred_len','training_windows','rank90','top1_energy','top5_energy','retained_energy']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(reports)
    with (output_dir / 'spectrum_values.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset','mode','singular_value','energy_fraction','cumulative_energy'])
        for r in reports:
            for i, values in enumerate(zip(r['singular_values'],r['energy_fraction'],r['cumulative_energy']), 1):
                writer.writerow([r['dataset'],i,*values])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--data_root', type=Path, default=ROOT/'dataset')
    parser.add_argument('--output_dir', type=Path, default=ROOT/'results/phase_svd_energy')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--reuse', action='store_true', help='Reuse reports only when data/source hashes and settings match')
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error('batch_size and threads must be positive')
    torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = [calibrate(name, args.data_root, args.output_dir, args.batch_size, args.reuse) for name in args.datasets]
    export_tables(reports, args.output_dir)
    render(reports, args.output_dir)
    print('Figures and data saved to: ' + str(args.output_dir), flush=True)


if __name__ == '__main__':
    main()
