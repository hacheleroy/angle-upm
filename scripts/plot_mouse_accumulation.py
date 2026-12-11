"""Redraw the fixed-display comparison of short and long contiguous recordings."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_submission_figures import imshow, read_csv, save, scores

ROOT = Path(__file__).resolve().parents[1]


def make_figure(reference, out):
    reference, out = Path(reference), Path(out)
    settings = json.loads((reference / 'settings.json').read_text())
    rows = read_csv(reference / 'scores.csv')
    data = {}
    for path in sorted(reference.glob('*.npz')):
        with np.load(path) as f:
            data.update({k: f[k] for k in f.files})
    checks = {}
    for row in rows:
        mouse, count = int(row['mouse']), int(row['frames'])
        key = f'm{mouse}_n{count}_{row["method"]}'
        actual = scores(-data[key], data[f'm{mouse}_reference_pd_db'], data[f'm{mouse}_reference_phase'])
        for metric in ('auc', 'signed_cnr'):
            np.testing.assert_allclose(actual[metric], float(row[metric]), atol=1e-12, rtol=0)
        checks[key] = actual
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 7.3), sharex=True, sharey=True)
    images = []
    for i, (mouse, count, long_count) in enumerate(((43, 1200, 4800), (43, 4800, 4800),
                                                   (45, 1296, 5184), (45, 5184, 5184))):
        prefix = f'm{mouse}_n{count}_'
        x, z = data[f'm{mouse}_x_mm'], data[f'm{mouse}_z_mm']
        power_reference = data[f'm{mouse}_n{long_count}_pd_mean'].max()
        pd_db = 10 * np.log10(np.maximum(data[prefix + 'pd_mean'], 1e-30) / power_reference)
        cfi = np.where(pd_db > -25, data[prefix + 'velocity_mm_s'], np.nan)
        values = (pd_db, cfi, data[prefix + 'ang'])
        limits, cmaps = ((-40, 0), (-37, 37), (-.03, .03)), ('gray', 'RdBu_r', 'RdBu_r')
        images = [imshow(ax, a, x, z, cmap=cmap, vmin=lim[0], vmax=lim[1])
                  for ax, a, cmap, lim in zip(axes[i], values, cmaps, limits)]
        duration = count / settings['sources'][str(mouse)]['frame_rate_hz']
        row = next(r for r in rows if int(r['mouse']) == mouse and int(r['frames']) == count and r['method'] == 'ang')
        titles = (f'({chr(97 + i*3)}) Mouse {mouse}, {duration:g} s',
                  f'({chr(98 + i*3)}) Conventional color Doppler',
                  f'({chr(99 + i*3)}) CNR {float(row["signed_cnr"]):.3f}; AUC {float(row["auc"]):.3f}')
        for ax, title in zip(axes[i], titles):
            ax.set_title(title, fontsize=7.5, loc='left', pad=5)
            ax.tick_params(labelsize=7)
        axes[i, 0].set_ylabel('Depth (mm)', fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Lateral position (mm)', fontsize=8)
    for j, (label, ticks) in enumerate((('Mean Doppler power (dB)', (-40, -20, 0)),
                                       ('Velocity (mm/s)', (-37, 0, 37)),
                                       ('Normalized signed\nAngle-UPM response', (-.03, 0, .03)))):
        box = [(.09, .03, .24, .012), (.405, .03, .24, .012), (.72, .03, .24, .012)][j]
        bar = fig.colorbar(images[j], cax=fig.add_axes(box), orientation='horizontal', ticks=ticks)
        bar.set_label(label, fontsize=7); bar.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=.075, right=.985, top=.985, bottom=.105, wspace=.20, hspace=.32)
    save(fig, out, 'fig_mouse_accumulation')
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'reference_results/mouse_accumulation')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/paper_figures')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
    make_figure(args.reference, args.out)
