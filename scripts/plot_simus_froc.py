"""Plot resolved pairs versus false responses under both UPM conventions."""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from prepare_submission_figures import COLORS, read_csv, save

ROOT = Path(__file__).resolve().parents[1]


def envelope(rows):
    """Nondominated attainable points, never interpolate between detectors."""
    pairs = sorted(set((float(r['mean_false_responses']), float(r['resolved_pair_fraction'])) for r in rows))
    best_at_x = {}
    for x, y in pairs:
        best_at_x[x] = max(y, best_at_x.get(x, -1.))
    points, best = [], -1.
    for x, y in best_at_x.items():
        if y > best + 1e-12:
            points.append((x, y)); best = y
    return np.asarray(points)


def make_figure(reference, out):
    reference, out = Path(reference), Path(out)
    with gzip.open(reference / 'operating_points.csv.gz', 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    heldout = read_csv(reference / 'heldout_summary.csv')
    methods = [('pd', '#4B7858', 'Doppler power'), ('rx', COLORS['rx'], 'Receive UPM'), ('ang', COLORS['ang'], 'Angle-UPM')]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.45))
    for row, subset in enumerate(('80', 'all')):
        for col, suffix in enumerate(('', '_rs')):
            ax = axes[row, col]
            for name, color, _ in methods:
                method = name if name == 'pd' else name + suffix
                selected = [r for r in rows if r['subset'] == subset and r['method'] == method]
                points = envelope(selected)
                # Extend a plateau to the displayed right edge; steps are the
                # best observed rate at a <= false-response budget, not mixtures.
                points = np.vstack([points, [max(4., points[-1, 0]), points[-1, 1]]])
                ax.step(points[:, 0], points[:, 1], where='post', color=color, lw=1.25)
                checked = [r for r in heldout if r['subset'] == subset and r['method'] == method
                           and float(r['training_false_budget']) <= 2]
                ax.scatter([float(r['mean_false_responses']) for r in checked],
                           [float(r['resolved_pair_fraction']) for r in checked],
                           s=24, marker='D', facecolor=color, edgecolor='white', linewidth=.5, zorder=4)
                base = next(r for r in selected if np.isclose(float(r['height']), .2 if name == 'pd' else .1)
                            and np.isclose(float(r['prominence']), .1 if name == 'pd' else .05))
                ax.scatter(float(base['mean_false_responses']), float(base['resolved_pair_fraction']),
                           s=55, marker='*', facecolor=color, edgecolor='black', linewidth=.4, zorder=5)
            ax.set(xlim=(-.035, 2.05), ylim=(-.035, 1.035), xticks=(0, .5, 1, 1.5, 2),
                   yticks=(0, .25, .5, .75, 1), xlabel='Mean false detections / profile', ylabel='Resolved-pair fraction')
            ax.grid(color='.91', lw=.5)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=7)
    titles = (r'(a) 80 $\mu$m; arXiv convention', r'(b) 80 $\mu$m; RS convention',
              '(c) All separations; arXiv convention', '(d) All separations; RS convention')
    for ax, title in zip(axes.ravel(), titles):
        ax.set_title(title, loc='left', fontsize=8, fontweight='bold')
    handles = [Line2D([], [], color=color, lw=1.5, label=label) for _, color, label in methods]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, 1.005), ncol=3, frameon=False, fontsize=8)
    handles = [Line2D([], [], color='.3', lw=1.25, label='Threshold sweep (same data)'),
               Line2D([], [], color='.3', lw=0, marker='D', ms=4, label='Test noise realizations'),
               Line2D([], [], color='.3', lw=0, marker='*', ms=7, label='Original detector')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, -.006), ncol=3, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=.08, right=.985, bottom=.145, top=.895, hspace=.48, wspace=.32)
    save(fig, out, 'fig_simus_froc')
    checks = {}
    for subset in ('80', 'all'):
        checks[subset] = {r['method']: {k: float(r[k]) if k == 'mean_false_responses' else int(r[k])
                         for k in ('conditions', 'resolved_pairs', 'complete_pairs', 'mean_false_responses')}
                         for r in heldout if r['subset'] == subset and float(r['training_false_budget']) == .5}
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'reference_results/simus_froc')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/paper_figures')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
    print(make_figure(args.reference, args.out))
