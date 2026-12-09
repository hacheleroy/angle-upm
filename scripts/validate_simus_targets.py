#!/usr/bin/env python3
"""SIMUS RF validation of localization, pair separation and false responses.

The external PyMUST SIMUS solver supplies all acoustic RF signals. Target
positions, physical axial offsets and detection rules are fixed independently of
power-Doppler masks. Run from the repository root; optional dependencies are
listed in requirements-validation.txt.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from angle_upm.beamform import Acquisition, beamform_fields, lever_arms
from angle_upm.core import upm_phase_sums, upm_rs_convention
from angle_upm.simus import simulate_points
from angle_upm.validation import score_target_profile

METHODS = ('pd', 'rx', 'ang', 'rx_rs', 'ang_rs')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def responses(fields, receive_c, angle_c, pd_reference):
    u = fields['U']
    scale = 2 * np.pi * (u.shape[-1] - 1)
    out = {'pd': np.mean(np.abs(u) ** 2, axis=1) / pd_reference}
    for name, key, offset in [('rx', 'Z_rx', receive_c), ('ang', 'Z_ang', angle_c)]:
        out[name] = upm_phase_sums(u, fields[key], offset)['UPM'] / scale
        out[name + '_rs'] = upm_rs_convention(u, fields[key], offset) / scale
    return out


def evaluate(x_um, profiles, truth_um):
    return {name: score_target_profile(x_um, y, truth_um,
            height=0.20 if name == 'pd' else 0.10,
            prominence=0.10 if name == 'pd' else 0.05)
            for name, y in profiles.items()}


def target(x, z, velocity, amplitude=1.0):
    return dict(x0=float(x), z0=float(z), vx=0.0, vz=velocity, amp=amplitude)


def beamformed_basis(out, acq, x, z, targets, frames, frame_rate, name):
    path = out / 'cache' / (name + '.npz')
    if path.exists():
        with np.load(path) as cache:
            return {key: cache[key] for key in ('U', 'Z_rx', 'Z_ang', 'B0')}, float(cache['rf_peak'])
    started = time.perf_counter()
    rf, metadata = simulate_points(acq, targets, frames, frame_rate)
    rf_peak = float(np.max(np.abs(rf)))
    fields = beamform_fields(rf, x, np.array([z]), acq, verbose=False)
    np.savez_compressed(path, rf_peak=rf_peak, **fields)
    if not (out / 'simulator.json').exists():
        write_json(out / 'simulator.json', metadata)
    print(f'Computed {name}: {time.perf_counter()-started:.1f} s', flush=True)
    return fields, rf_peak


def mix(first, second, coefficient, noise):
    return {key: first[key] + coefficient * second[key] + noise[key] for key in first}


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('method', 'separation_um', 'amplitude_ratio', 'noise_fraction'))
        groups.setdefault(key, []).append(row)
    summary = []
    for (method, separation, amplitude, noise), items in sorted(groups.items()):
        errors = [r['localization_mae_um'] for r in items if r['localization_mae_um'] is not None]
        summary.append(dict(method=method, separation_um=separation, amplitude_ratio=amplitude,
            noise_fraction=noise, conditions=len(items),
            correct_pair_fraction=float(np.mean([r['correctly_separated'] for r in items])),
            mean_matched_targets=float(np.mean([r['matched_targets'] for r in items])),
            mean_false_peaks=float(np.mean([r['false_peaks'] for r in items])),
            mean_wrong_direction_peaks=float(np.mean([r['wrong_direction_peaks'] for r in items])),
            median_localization_mae_um=float(np.median(errors)) if errors else None))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/simus_validation'))
    parser.add_argument('--frames', type=int, default=40)
    parser.add_argument('--noise-seeds', type=int, default=8)
    parser.add_argument('--phase-count', type=int, default=4)
    parser.add_argument('--separations-um', default='40,80,120,160,240,320,480,640')
    parser.add_argument('--seed', type=int, default=20261209)
    args = parser.parse_args()
    out = args.out
    (out / 'cache').mkdir(parents=True, exist_ok=True)
    acq = Acquisition()
    xc, zc, velocity, frame_rate = 0.431e-3, 11e-3, 6e-3, 1000.0
    x = np.arange(-.170e-3, 1.032e-3, 2e-6)
    x_um = (x - xc) * 1e6
    z0 = zc - velocity * (args.frames - 1) / 2 / frame_rate
    separations = [float(item) for item in args.separations_um.split(',')]
    phases = np.arange(args.phase_count) * 2 * np.pi / args.phase_count
    wrapped_phases = (phases + np.pi) % (2 * np.pi) - np.pi
    axial_offsets = wrapped_phases / (4 * np.pi * acq.fc / acq.c0)
    sa, sr = lever_arms(acq, zc, xc)
    receive_c, angle_c = .32, .32 * sa / sr
    protocol = dict(solver='PyMUST SIMUS', pymust_version=version('pymust'),
        frames=args.frames, frame_rate_hz=frame_rate, velocity_m_s=velocity,
        center_x_m=xc, profile_depth_m=zc, starting_depth_m=z0,
        separations_um=separations, nominal_relative_phases_rad=phases.tolist(),
        relative_axial_offsets_um=(axial_offsets * 1e6).tolist(),
        amplitude_ratios=[1.0, .5], noise_fraction=.02, noise_seeds=args.noise_seeds,
        seed=args.seed, receive_c=receive_c, angle_c=angle_c,
        lateral_sampling_um=2.0, n_samples=1600, temporal_filter='identity; no tissue clutter',
        noise_definition='White real RF noise RMS = 0.02 times the isolated-target RF peak',
        detector=dict(upm_height=.10, upm_prominence=.05, pd_height=.20, pd_prominence=.10,
                      pd_normalization='peak noiseless isolated-target power',
                      minimum_peak_distance_um=20., maximum_localization_error_um=20.,
                      pair_localization_tolerance='min(20 um, separation/4)',
                      maximum_valley_fraction=.5, require_no_false_or_wrong_direction_peaks=True),
        mixtures='Real linear superposition of separately SIMUS-generated target fields; direct two-target RF checks included',
        phase_variation='Physical sub-wavelength axial offsets; all SIMUS reflection coefficients are real',
        interpretation='Fractions describe the sampled axial-offset/noise conditions, not a population resolution limit')
    if (out / 'protocol.json').exists():
        if json.loads((out / 'protocol.json').read_text()) != protocol:
            raise ValueError('Existing results use a different protocol. Choose a new output directory.')
    write_json(out / 'protocol.json', protocol)
    single, peak = beamformed_basis(out, acq, x, zc, [target(xc, z0, velocity)],
                                    args.frames, frame_rate, 'single')
    pd_reference = float(np.mean(np.abs(single['U']) ** 2, axis=1).max())
    empty = {key: np.zeros_like(value) for key, value in single.items()}
    noise_fields = [(-1, .0, empty)]
    for seed in range(args.noise_seeds):
        cache = out / 'cache' / f'noise_{seed:02}.npz'
        if cache.exists():
            with np.load(cache) as saved:
                fields = {key: saved[key] for key in single}
        else:
            rng = np.random.default_rng(args.seed + seed)
            noise = rng.standard_normal((1600, acq.n_elements, len(acq.angles_deg), args.frames), dtype=np.float32)
            noise *= peak * .02
            fields = beamform_fields(noise, x, np.array([zc]), acq, verbose=False)
            np.savez_compressed(cache, **fields)
            print(f'Computed RF-noise realization {seed+1}/{args.noise_seeds}', flush=True)
        noise_fields.append((seed, .02, fields))
    singles = []
    examples = {'x_um': x_um}
    for seed, fraction, noise in noise_fields:
        profiles = responses({key: single[key] + noise[key] for key in single}, receive_c, angle_c, pd_reference)
        for method, score in evaluate(x_um, profiles, [0.0]).items():
            singles.append(dict(method=method, noise_seed=seed, noise_fraction=fraction, **score))
        if seed == -1:
            for method, y in profiles.items(): examples[f'single_{method}'] = y
    write_csv(out / 'single_target_scores.csv', singles)
    rows, direct_checks = [], []
    for separation in separations:
        positions = [xc - separation * .5e-6, xc + separation * .5e-6]
        for phase_index, (phase, axial_offset) in enumerate(zip(phases, axial_offsets)):
            suffix = '' if phase_index == 0 else f'_axial_{phase_index}'
            first, _ = beamformed_basis(out, acq, x, zc,
                [target(positions[0], z0, velocity, 1.), target(positions[1], z0 + axial_offset, velocity, 0.)],
                args.frames, frame_rate, f'pair_{separation:g}_left{suffix}')
            second, _ = beamformed_basis(out, acq, x, zc,
                [target(positions[0], z0, velocity, 0.), target(positions[1], z0 + axial_offset, velocity, 1.)],
                args.frames, frame_rate, f'pair_{separation:g}_right{suffix}')
            if separation == 120 and phase_index in (0, 1):
                direct, _ = beamformed_basis(out, acq, x, zc,
                    [target(positions[0], z0, velocity, 1.), target(positions[1], z0 + axial_offset, velocity, 1.)],
                    args.frames, frame_rate, f'joint_axial_{phase_index}')
                errors = {key: float(np.linalg.norm(direct[key] - first[key] - second[key]) /
                                     np.linalg.norm(direct[key])) for key in ('U', 'Z_rx', 'Z_ang')}
                direct_checks.append(dict(axial_offset_um=float(axial_offset*1e6), relative_field_errors=errors))
                if max(errors.values()) > .01:
                    raise ValueError(f'Direct SIMUS superposition check failed: {errors}')
            for amplitude in (1., .5):
                coefficient = amplitude
                for seed, fraction, noise in noise_fields:
                    profiles = responses(mix(first, second, coefficient, noise), receive_c, angle_c, pd_reference)
                    scores = evaluate(x_um, profiles, [-separation/2, separation/2])
                    for method, score in scores.items():
                        rows.append(dict(method=method, separation_um=separation, amplitude_ratio=amplitude,
                            nominal_relative_phase_rad=float(phase), relative_axial_offset_um=float(axial_offset*1e6), phase_index=phase_index,
                            noise_seed=seed, noise_fraction=fraction, **score))
                    if amplitude == 1 and phase_index == 0 and seed == -1 and separation in (120, 320, 640):
                        for method, y in profiles.items(): examples[f'pair_{separation:g}_{method}'] = y
        write_csv(out / 'pair_scores.csv', rows)
        print(f'Scored {separation:g} um; {len(rows)} paired method/condition scores', flush=True)
    summary = summarize(rows)
    write_csv(out / 'separation_summary.csv', summary)
    np.savez_compressed(out / 'figure_inputs.npz', **examples)
    result = dict(protocol=protocol, pd_reference=pd_reference, rf_peak=peak,
        single_target_scores=singles, direct_simus_checks=direct_checks,
        primary_equal_amplitude=[row for row in summary if row['amplitude_ratio'] == 1.],
        versions={name:version(name) for name in ('pymust','numpy','scipy')})
    write_json(out / 'summary.json', result)
    print(json.dumps({'single_target_scores':singles[:5], 'direct_checks':direct_checks,
                      'primary':result['primary_equal_amplitude']},indent=2),flush=True)


if __name__ == '__main__':
    main()
