"""Compare contiguous temporal prefixes using fixed full-angle reference masks.

Run after run_mbtrace.py --accumulation-frames. The saved r1 arrays are complex
lag-one sums, so velocity is calculated after accumulation, never by averaging
wrapped phase maps. These mask scores are diagnostic, not independent truth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from angle_upm.analysis import detection_metrics

MAPS = {'rx': 'upm_rx_0.32', 'ang': 'upm_ang_0.1725',
        'angcal': 'upm_angcal_0.1725'}
CASES = ((43, (1200, 2400, 4800), 'ulm43_1200', 'ulm43_pair_11_iqplain'),
         (45, (1296, 2592, 5184), 'ulm45_replication/reference', 'ulm45_replication/pair_11'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(results, references, out):
    out.mkdir(parents=True, exist_ok=True)
    data, rows, sources, agreement = {}, [], {}, {}
    for mouse, counts, ref_name, previous_name in CASES:
        directory = results / f'mouse{mouse}_accumulation'
        summary = json.loads((directory / 'summary.json').read_text())
        ref_path = references / ref_name / 'arrays.npz'
        with np.load(ref_path) as f:
            ref = {k: f[k] for k in ('map_x_mm', 'map_z_mm', 'map_pd', 'map_phase')}
        pd_db = 10 * np.log10(np.maximum(ref['map_pd'], 1e-30) / ref['map_pd'].max())
        flow, bg = pd_db > -20, pd_db < -35
        data[f'm{mouse}_reference_pd_db'] = pd_db
        data[f'm{mouse}_reference_phase'] = ref['map_phase']
        sources[str(mouse)] = {'acquisition': summary['data'], 'frame_rate_hz': summary['frame_rate_hz'],
            'center_frequency_hz': summary['center_frequency'], 'sound_speed_m_s': summary['sound_speed'],
            'block_frames': summary['svd'][1], 'svd_low': summary['svd'][0],
            'calibration_prefix_frames': summary['calibration']['prefix_frames'],
            'reference_arrays_sha256': sha(ref_path), 'reference_flow_pixels': int(flow.sum()),
            'reference_background_pixels': int(bg.sum()), 'accumulation_sha256': {}}
        for count in counts:
            path = directory / f'accumulation_map_{count:05d}.npz'
            with np.load(path) as f:
                a = {k: f[k] for k in f.files}
            for coordinate in ('x_mm', 'z_mm'):
                np.testing.assert_allclose(a[coordinate], ref['map_' + coordinate], atol=1e-6, rtol=0)
                data[f'm{mouse}_{coordinate}'] = a[coordinate]
            pairs = int(a['n_pairs'])
            prefix = f'm{mouse}_n{count}_'
            data[prefix + 'pd_mean'] = a['pd'] / count
            data[prefix + 'phase'] = np.angle(a['r1'])
            data[prefix + 'velocity_mm_s'] = (np.angle(a['r1']) * summary['sound_speed']
                * summary['frame_rate_hz'] / (4 * np.pi * summary['center_frequency']) * 1e3)
            data[prefix + 'frames'] = np.asarray(count)
            data[prefix + 'n_pairs'] = np.asarray(pairs)
            for method, key in MAPS.items():
                normalized = -a[key] / (2 * np.pi * pairs)
                data[prefix + method] = normalized
                # detection_metrics expects stored UPM, opposite the display sign.
                metrics = detection_metrics(-normalized, pd_db, ref['map_phase'])
                rows.append(dict(mouse=mouse, frames=count, duration_s=count / summary['frame_rate_hz'],
                    n_pairs=pairs, method=method, **metrics,
                    background_std=float(np.std(normalized[bg])),
                    flow_mean_magnitude=float(np.mean(np.abs(normalized[flow]))),
                    flow_direction_agreement=float(np.mean(np.sign(normalized[flow]) == np.sign(ref['map_phase'][flow])))))
            sources[str(mouse)]['accumulation_sha256'][str(count)] = sha(path)
            if count == counts[0] and (references / previous_name / 'arrays.npz').exists():
                old_path = references / previous_name / 'arrays.npz'
                with np.load(old_path) as old:
                    agreement[str(mouse)] = {'previous_arrays_sha256': sha(old_path),
                        'pd_correlation': float(np.corrcoef(a['pd'].ravel(), old['map_pd'].ravel())[0, 1]),
                        'wrapped_phase_mae_rad': float(np.mean(np.abs(np.angle(np.exp(1j * (
                            np.angle(a['r1'][flow]) - old['map_phase'][flow])))))),
                        **{method + '_correlation': float(np.corrcoef(a[key].ravel(), old['map_' + key].ravel())[0, 1])
                           for method, key in MAPS.items()}}
    with (out / 'scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    # Keep each prefix independently readable and avoid one large binary blob.
    common = {k: v for k, v in data.items() if '_n' not in k}
    np.savez_compressed(out / 'reference_masks.npz', **common)
    for mouse, counts, _, _ in CASES:
        for count in counts:
            prefix = f'm{mouse}_n{count}_'
            np.savez_compressed(out / f'm{mouse}_n{count}.npz',
                                **{k: v for k, v in data.items() if k.startswith(prefix)})
    settings = {'sources': sources, 'short_prefix_reconstruction_agreement': agreement,
        'scoring': {'flow_db': -20, 'background_db': -35,
                    'masks': 'fixed original full-angle PD and Kasai phase from the initial short window (9 angles mouse 43; 7 mouse 45)',
                    'ground_truth': False},
        'display': {'positive': 'toward probe', 'upm_limit': .03,
                    'pd_db_range': [-40, 0], 'cfi_pd_mask_db': -25,
                    'pd_reference': 'maximum mean PD of the longest prefix, fixed within each animal',
                    'velocity_limit_mm_s': 37.0},
        'notes': ['All prefixes are contiguous and nested.',
                  'Identical fixed-length temporal filters; no pairs across block boundaries.',
                  'Phase calibration estimated on the first short prefix and frozen.',
                  'Accumulating r1 precedes taking its argument. No spatial smoothing.']}
    (out / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8', newline='\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--references', type=Path, default=ROOT / 'results')
    parser.add_argument('--out', type=Path, default=ROOT / 'reference_results/mouse_accumulation')
    args = parser.parse_args()
    for row in collect(args.results, args.references, args.out):
        print(row)
