"""Rescore saved SIMUS profiles for detector-threshold and axial-offset sensitivity.

The default input is a bundled compact profile archive, so the analysis runs on
CPU without RF or PyMUST. Use --source after validate_simus_targets.py to rebuild
that archive from its cached complex fields. No new acoustic RF is generated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from angle_upm.validation import score_target_profile

METHODS = ('pd', 'rx', 'ang', 'rx_rs', 'ang_rs')
FACTORS = (.5, .75, 1., 1.5, 2.)


def csv_text(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue()


def collect_profiles(source, out):
    """Collect all equal-amplitude noisy cases and one specified noiseless pair."""
    from validate_simus_targets import responses
    metadata = json.loads((source / 'summary.json').read_text())
    protocol = metadata['protocol']
    with np.load(source / 'figure_inputs.npz') as f:
        data = {'x_um': f['x_um']}
    def fields(name):
        with np.load(source / 'cache' / f'{name}.npz') as f:
            return {k: f[k] for k in ('U', 'Z_rx', 'Z_ang', 'B0')}
    noise = [fields(f'noise_{i:02}') for i in range(protocol['noise_seeds'])]
    cases = {k: [] for k in ('separation_um', 'phase_index', 'relative_axial_offset_um', 'noise_seed')}
    profiles = {method: [] for method in METHODS}
    for separation in protocol['separations_um']:
        for phase, offset in enumerate(protocol['relative_axial_offsets_um']):
            suffix = '' if phase == 0 else f'_axial_{phase}'
            left, right = [fields(f'pair_{separation:g}_{side}{suffix}') for side in ('left', 'right')]
            for seed, perturbation in enumerate(noise):
                y = responses({k: left[k] + right[k] + perturbation[k] for k in left},
                              protocol['receive_c'], protocol['angle_c'], metadata['pd_reference'])
                for method in METHODS:
                    profiles[method].append(y[method])
                for key, value in zip(cases, (separation, phase, offset, seed)):
                    cases[key].append(value)
            if separation == 80 and phase == 1:
                example = responses({k: left[k] + right[k] for k in left},
                                    protocol['receive_c'], protocol['angle_c'], metadata['pd_reference'])
                for method in METHODS:
                    data['example_80_' + method] = example[method]
    data.update({key: np.asarray(value) for key, value in cases.items()})
    data.update({'profile_' + key: np.stack(value) for key, value in profiles.items()})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'profile_inputs.npz', **data)
    settings = {'source_protocol': protocol, 'amplitude_ratio': 1.0,
        'factors': list(FACTORS), 'threshold_rule': 'Multiply both height and prominence by the same factor within each method.',
        'base_thresholds': {'pd': {'height': .2, 'prominence': .1}, 'upm': {'height': .1, 'prominence': .05}},
        'analysis_status': 'Post hoc sensitivity check on the same simulated acquisitions; not an independent validation dataset.',
        'source_summary_sha256': hashlib.sha256((source / 'summary.json').read_bytes()).hexdigest(),
        'example': {'separation_um': 80.0, 'relative_axial_offset_um': protocol['relative_axial_offsets_um'][1],
                    'phase_index': 1, 'noise_fraction': 0.0,
                    'selection': 'Specified noiseless 80 um pair at the first positive axial offset; no search over noise realizations.'}}
    (out / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8', newline='\n')


def calculate(reference):
    with np.load(reference / 'profile_inputs.npz') as f:
        data = {k: f[k] for k in f.files}
    rows = []
    for i, separation in enumerate(data['separation_um']):
        for method in METHODS:
            for factor in FACTORS:
                height = (.2 if method == 'pd' else .1) * factor
                prominence = (.1 if method == 'pd' else .05) * factor
                result = score_target_profile(data['x_um'], data['profile_' + method][i],
                                              [-separation / 2, separation / 2], height=height, prominence=prominence)
                rows.append(dict(separation_um=float(separation), phase_index=int(data['phase_index'][i]),
                    relative_axial_offset_um=float(data['relative_axial_offset_um'][i]),
                    noise_seed=int(data['noise_seed'][i]), amplitude_ratio=1., noise_fraction=.02,
                    method=method, threshold_factor=factor, height=height, prominence=prominence, **result))
    threshold, axial = [], []
    for separation in sorted(set(data['separation_um'])):
        for method in METHODS:
            for factor in FACTORS:
                items = [r for r in rows if r['separation_um'] == separation and r['method'] == method and r['threshold_factor'] == factor]
                threshold.append(dict(separation_um=float(separation), method=method, threshold_factor=factor,
                    height=items[0]['height'], prominence=items[0]['prominence'], conditions=len(items),
                    correct_pairs=sum(r['correctly_separated'] for r in items),
                    mean_unmatched_peaks=float(np.mean([r['false_peaks'] for r in items]))))
            for phase in sorted(set(data['phase_index'])):
                items = [r for r in rows if r['separation_um'] == separation and r['method'] == method
                         and r['threshold_factor'] == 1 and r['phase_index'] == phase]
                axial.append(dict(separation_um=float(separation), method=method, phase_index=int(phase),
                    relative_axial_offset_um=items[0]['relative_axial_offset_um'], conditions=len(items),
                    correct_pairs=sum(r['correctly_separated'] for r in items)))
    return rows, threshold, axial, data


def table_tex(threshold, axial):
    lines = [r'\begin{table}[H]', r'\centering', r'\small',
        r'\caption{Complete correct-pair counts for equal-amplitude SIMUS targets separated laterally by \SI{80}{\micro\metre}. (a) Detector sensitivity across four physical axial offsets and eight noise realizations (32 conditions). The factor multiplies both peak height $h$ and prominence $p$; the displayed thresholds are for UPM, and PD uses $2h$ and $2p$. (b) Axial-offset breakdown at the manuscript thresholds (factor 1), with eight noise realizations per offset. Rx and Angle denote our receive- and angle-domain implementations; A and R denote arXiv:2505.21384v3 and Research Square doi:10.21203/rs.3.rs-9488223/v1. These are paired, post hoc sensitivity checks on the same simulated data.}',
        r'\label{tab:simus-sensitivity}', r'\begin{tabular}{rrrrrrrr}', r'\toprule',
        r'\multicolumn{8}{l}{(a) Threshold sensitivity}\\',
        r'Factor & $h$ & $p$ & PD & Rx A & Angle A & Rx R & Angle R\\', r'\midrule']
    for factor in FACTORS:
        items = [next(r for r in threshold if r['separation_um'] == 80 and r['method'] == method
                      and r['threshold_factor'] == factor) for method in METHODS]
        # Present conventions side by side, keeping the primary pair together.
        ordered = [items[i] for i in (0, 1, 2, 3, 4)]
        cells = [f'{factor:g}', f'{.1 * factor:g}', f'{.05 * factor:g}']
        cells += [f'{r["correct_pairs"]}/{r["conditions"]}' for r in ordered]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\par\medskip', r'\begin{tabular}{rrrrrr}', r'\toprule',
        r'\multicolumn{6}{l}{(b) Axial-offset dependence at factor 1}\\',
        r'Offset ($\mu$m) & PD & Rx A & Angle A & Rx R & Angle R\\', r'\midrule']
    for phase in range(4):
        items = [next(r for r in axial if r['separation_um'] == 80 and r['method'] == method and r['phase_index'] == phase)
                 for method in METHODS]
        cells = [f'{items[0]["relative_axial_offset_um"]:+.3f}' if phase else '0']
        cells += [f'{r["correct_pairs"]}/{r["conditions"]}' for r in items]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(lines)


def write_analysis(reference, out, *, verify=False):
    rows, threshold, axial, data = calculate(reference)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {'threshold_scores.csv': csv_text(rows), 'threshold_summary.csv': csv_text(threshold),
               'axial_offset_summary.csv': csv_text(axial), 'simus_sensitivity_table.tex': table_tex(threshold, axial)}
    for name, text in outputs.items():
        if verify:
            assert (reference / name).read_text(encoding='utf-8') == text, f'Regeneration differs: {name}'
        (out / name).write_text(text, encoding='utf-8', newline='\n')
    # The base detector must reproduce the earlier paired score table exactly.
    original_path = reference.parent / 'simus_validation/pair_scores.csv'
    with original_path.open(newline='') as f:
        original = list(csv.DictReader(f))
    for item in threshold:
        if item['threshold_factor'] != 1: continue
        expected = [r for r in original if float(r['separation_um']) == item['separation_um'] and r['method'] == item['method']
                    and float(r['amplitude_ratio']) == 1 and float(r['noise_fraction']) == .02]
        assert item['conditions'] == len(expected)
        assert item['correct_pairs'] == sum(r['correctly_separated'] == 'True' for r in expected)
    example = {method: score_target_profile(data['x_um'], data['example_80_' + method], [-40., 40.],
                height=.2 if method == 'pd' else .1, prominence=.1 if method == 'pd' else .05) for method in METHODS}
    assert example['ang']['correctly_separated'] and example['rx']['correctly_separated']
    assert not example['pd']['correctly_separated']
    return {'rescored_cases': len(rows), 'all_40_primary_counts_match': True,
            'angle_80_threshold_counts': [r['correct_pairs'] for r in threshold if r['separation_um'] == 80 and r['method'] == 'ang'],
            'angle_80_axial_counts': [r['correct_pairs'] for r in axial if r['separation_um'] == 80 and r['method'] == 'ang'],
            'successful_example': example}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='SIMUS run with cache; rebuild compact profiles without generating RF.')
    parser.add_argument('--reference', type=Path, default=ROOT / 'reference_results/simus_sensitivity')
    parser.add_argument('--out', type=Path, help='Default: write back to --reference.')
    args = parser.parse_args()
    if args.source: collect_profiles(args.source, args.reference)
    print(json.dumps(write_analysis(args.reference, args.out or args.reference), indent=2))
