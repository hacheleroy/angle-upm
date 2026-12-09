"""Detection/false-response trade-offs from saved SIMUS profiles, on CPU.

Threshold envelopes are post hoc descriptions of these acquisitions. A separate
leave-one-noise-field-out calculation selects one height/prominence pair on seven
noise fields and evaluates it on the eighth. Neither analysis establishes a
population resolution limit or validates a threshold on independent geometry.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from angle_upm.validation import score_target_profile

METHODS = ('pd', 'rx', 'ang', 'rx_rs', 'ang_rs')
# Native UPM units; PD thresholds are twice these values, as in the primary
# detector. Each height is crossed with every prominence; p/h is not fixed.
HEIGHTS = np.unique(np.round(np.r_[.005, np.arange(.01, 1.001, .01), .0375, .075, 1.25, 2.], 8))
PROMINENCES = np.array([0., .005, .01, .0125, .01875, .025, .0375, .05, .075, .1, .15, .2, .3, .5, 1., 2.])
BUDGETS = (0., .125, .25, .5, 1., 2., 4.)
CONVENTIONS = {'arxiv': 'arXiv:2505.21384v3, Methods (same product ordering as v1)',
               'rs': 'Research Square doi:10.21203/rs.3.rs-9488223/v1'}


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def profile_scores(x, y, truth, thresholds):
    """Cache threshold-independent peaks, then match every distinct candidate set.

    scipy applies height, distance and prominence in that order. Removing peaks
    below a height threshold cannot change the distance selection among the
    remaining, higher peaks. Thus find_peaks(height=0, distance=...) followed by
    height/prominence filtering is equivalent here. We verify against the public
    scorer at the original five settings on every input profile.
    """
    dx = float(np.median(np.diff(x)))
    distance = max(1, int(np.ceil(20. / dx - 1e-7)))
    peaks, props = find_peaks(y, height=0., prominence=0., distance=distance)
    wrong, neg = find_peaks(-y, height=0., prominence=0., distance=distance)
    tolerance = min(20., float(truth[1] - truth[0]) / 4.)
    error = np.abs(truth[:, None] - x[peaks][None, :])
    cache = {}
    values = []
    for height, prominence in thresholds:
        selected = np.flatnonzero((props['peak_heights'] >= height) & (props['prominences'] >= prominence))
        nwrong = int(np.sum((neg['peak_heights'] >= height) & (neg['prominences'] >= prominence)))
        key = (tuple(selected), nwrong)
        if key not in cache:
            matches = []
            if len(selected):
                e = error[:, selected]
                cost = np.full((2, len(selected) + 2), 1000.)
                cost[:, :len(selected)] = np.where(e <= tolerance + 1e-8, e, 1e9)
                rows, cols = linear_sum_assignment(cost)
                matches = [int(peaks[selected[j]]) for i, j in zip(rows, cols)
                           if j < len(selected) and e[i, j] <= tolerance + 1e-8]
            unmatched = len(selected) - len(matches)
            resolved = False
            if len(matches) == 2:
                a, b = sorted(matches)
                resolved = bool(np.min(y[a:b + 1]) / min(y[a], y[b]) <= .5)
            complete = resolved and unmatched == 0 and nwrong == 0
            cache[key] = (len(matches), unmatched, nwrong, int(resolved), int(complete))
        values.append(cache[key])
    return np.asarray(values, dtype=np.int16)


def choose(counts, thresholds, mask, budget):
    """One global detector per subset; maximize resolved pairs at mean FP budget.

    Ties: more matched targets, fewer total false responses, higher height,
    higher prominence. Selection never sees the held-out noise field.
    """
    total = counts[mask].sum(axis=0, dtype=np.int64)
    false = total[:, 1] + total[:, 2]
    eligible = np.flatnonzero(false <= budget * int(mask.sum()) + 1e-10)
    return int(max(eligible, key=lambda j: (total[j, 3], total[j, 0], -false[j], thresholds[j, 0], thresholds[j, 1])))


def metrics(total, n):
    return dict(conditions=int(n), matched_targets=int(total[0]), target_recall=float(total[0] / (2 * n)),
                unmatched_peaks=int(total[1]), wrong_direction_peaks=int(total[2]),
                mean_false_responses=float((total[1] + total[2]) / n),
                resolved_pairs=int(total[3]), resolved_pair_fraction=float(total[3] / n),
                complete_pairs=int(total[4]), complete_pair_fraction=float(total[4] / n))


def calculate(reference):
    with np.load(reference / 'profile_inputs.npz') as f:
        data = {key: f[key] for key in f.files}
    grid = np.array([(h, p) for h in HEIGHTS for p in PROMINENCES])
    subsets = [('all', np.ones(len(data['separation_um']), dtype=bool))]
    subsets += [(f'{d:g}', data['separation_um'] == d) for d in np.unique(data['separation_um'])]
    operating, frontier, heldout, selections = [], [], [], []
    checks = 0
    for method in METHODS:
        thresholds = grid * (2. if method == 'pd' else 1.)
        counts = []
        for i, separation in enumerate(data['separation_um']):
            truth = np.array([-separation / 2, separation / 2])
            scored = profile_scores(data['x_um'], data['profile_' + method][i], truth, thresholds)
            for factor in (.5, .75, 1., 1.5, 2.):
                h, p = np.array([.1, .05]) * factor * (2. if method == 'pd' else 1.)
                j = np.flatnonzero(np.isclose(thresholds[:, 0], h) & np.isclose(thresholds[:, 1], p))[0]
                exact = score_target_profile(data['x_um'], data['profile_' + method][i], truth, height=h, prominence=p)
                wanted = [exact['matched_targets'], exact['false_peaks'], exact['wrong_direction_peaks'],
                          int(exact['matched_targets'] == 2 and exact['valley_fraction'] <= .5), int(exact['correctly_separated'])]
                np.testing.assert_array_equal(scored[j], wanted)
                checks += 1
            counts.append(scored)
        counts = np.stack(counts)
        for subset, mask in subsets:
            totals = counts[mask].sum(axis=0, dtype=np.int64)
            common = dict(subset=subset, method=method)
            for j, (h, p) in enumerate(thresholds):
                operating.append(dict(**common, height=float(h), prominence=float(p), **metrics(totals[j], mask.sum())))
            for budget in BUDGETS:
                j = choose(counts, thresholds, mask, budget)
                frontier.append(dict(**common, false_budget=budget, height=float(thresholds[j, 0]),
                                     prominence=float(thresholds[j, 1]), **metrics(totals[j], mask.sum())))
                if subset not in ('all', '80'):
                    continue
                validation_total = np.zeros(5, dtype=np.int64)
                for seed in np.unique(data['noise_seed']):
                    train = mask & (data['noise_seed'] != seed)
                    test = mask & (data['noise_seed'] == seed)
                    k = choose(counts, thresholds, train, budget)
                    observed = counts[test, k].sum(axis=0, dtype=np.int64)
                    validation_total += observed
                    selections.append(dict(**common, training_false_budget=budget, held_out_noise_seed=int(seed),
                        height=float(thresholds[k, 0]), prominence=float(thresholds[k, 1]),
                        **metrics(observed, test.sum())))
                heldout.append(dict(**common, training_false_budget=budget, **metrics(validation_total, mask.sum())))
        print(f'Scored {method}: {len(data["separation_um"])} profiles x {len(grid)} detectors', flush=True)
    return operating, frontier, heldout, selections, checks, len(grid)


def table_tex(heldout):
    labels = {'pd': 'Doppler power', 'rx': 'Receive, arXiv', 'ang': 'Angle, arXiv',
              'rx_rs': 'Receive, RS', 'ang_rs': 'Angle, RS'}
    lines = [r'\begin{table}[H]', r'\centering', r'\small',
        r'\caption{Leave-one-noise-field-out threshold selection for equal-amplitude SIMUS pairs separated by \SI{80}{\micro\metre}. In each fold, one height/prominence pair maximizes the resolved-pair count on the other seven noise fields under the stated mean false-response budget. False responses include unmatched and wrong-direction peaks in the full \SI{1.2}{mm} profile. Columns report held-out outcomes pooled over all eight folds (32 conditions); the training budget is not imposed on the held-out data. Resolved pairs meet the localization and valley criteria but may have additional responses; complete pairs additionally have no false responses. All folds use the same four geometries. arXiv and RS denote the two product conventions, not different receive-UPM software pipelines.}',
        r'\label{tab:simus-froc}', r'\begin{tabular}{llrrrr}', r'\toprule',
        r'Budget & Method & Targets & Resolved & Complete & Mean false\\', r'\midrule']
    for budget in (0., .25, .5):
        for method in METHODS:
            r = next(row for row in heldout if row['subset'] == '80' and row['method'] == method
                     and row['training_false_budget'] == budget)
            lines.append(f'{budget:g} & {labels[method]} & {r["matched_targets"]}/64 & '
                         f'{r["resolved_pairs"]}/32 & {r["complete_pairs"]}/32 & {r["mean_false_responses"]:.3f}' + r'\\')
        if budget != .5: lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(lines)


def write_analysis(reference, out, *, verify=False):
    operating, frontier, heldout, selections, checks, detectors = calculate(reference)
    settings = dict(input_sha256=hashlib.sha256((reference / 'profile_inputs.npz').read_bytes()).hexdigest(),
        height_grid_upm=HEIGHTS.tolist(), prominence_grid_upm=PROMINENCES.tolist(),
        pd_threshold_multiplier=2, detectors_per_method=detectors, false_budgets=list(BUDGETS),
        conventions=CONVENTIONS, amplitude_ratio=1., noise_fraction=.02,
        false_response_definition='Unmatched positive peaks plus all wrong-direction peaks per full 1.2 mm profile; not a voxel false-positive rate.',
        resolved_pair_definition='Both target positions matched within min(20 um, separation/4), valley <= half the weaker peak; extra responses allowed and counted separately.',
        complete_pair_definition='Resolved pair and zero unmatched or wrong-direction peaks, identical to the primary detector.',
        threshold_selection='Maximize resolved pairs; ties favor more target matches, fewer false responses, higher height, then higher prominence.',
        envelope_status='Post hoc attainable envelopes on these saved data; each operating point uses one detector across all conditions in its subset.',
        cross_validation='Leave one of eight paired noise fields out; choose thresholds on seven and test on the eighth, retaining all four axial offsets. Training false budgets need not hold on test data. Geometry is not held out.',
        inference='Descriptive repeated measurements of four geometries with shared noise; no population confidence intervals or native-blood claims.',
        exact_original_detector_checks=checks)
    compressed = bytearray(gzip.compress(csv_bytes(operating), mtime=0))
    # Python 3.12 delegates mtime=0 compression to zlib, which otherwise records
    # a different gzip OS byte on Windows and Linux. Use RFC 1952's unknown OS.
    compressed[9] = 255
    outputs = {'operating_points.csv.gz': bytes(compressed),
               'budget_envelopes.csv': csv_bytes(frontier), 'heldout_summary.csv': csv_bytes(heldout),
               'heldout_thresholds.csv': csv_bytes(selections),
               'simus_froc_table.tex': table_tex(heldout).encode(),
               'settings.json': (json.dumps(settings, indent=2) + '\n').encode()}
    out.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        if verify:
            assert (out / name).read_bytes() == content, f'Regeneration differs: {name}'
        else:
            (out / name).write_bytes(content)
    return dict(detectors_per_method=detectors, profile_detector_scores=256 * 5 * detectors,
                exact_original_detector_checks=checks, operating_points=len(operating),
                heldout_80=[r for r in heldout if r['subset'] == '80' and r['training_false_budget'] in (0., .25, .5)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'reference_results/simus_sensitivity')
    parser.add_argument('--out', type=Path, default=ROOT / 'reference_results/simus_froc')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(json.dumps(write_analysis(args.reference, args.out, verify=args.verify), indent=2))
