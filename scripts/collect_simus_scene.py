"""Replace Figure 4 inputs with the independent SIMUS direction/clutter scene.

Other figures retain their bundled inputs. This collector changes no beamforming,
mask, detection threshold or source recording.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import prepare_submission_figures as plots

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arrays', type=Path, required=True)
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--truth', type=Path, required=True)
    p.add_argument('--base', type=Path, default=ROOT/'reference_results/presentation')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    truth = json.loads(a.truth.read_text())
    if truth['solver'] != 'PyMUST SIMUS':
        raise ValueError('Figure 4 requires the independently simulated SIMUS scene')
    summary = json.loads(a.summary.read_text())
    with np.load(a.base/'presentation_inputs.npz') as d:
        inputs = {key:d[key] for key in d.files}
    with np.load(a.arrays) as d:
        names = [key.split('__',1)[1] for key in inputs if key.startswith('synthetic__')]
        for name in set(names+['profile_phase','profile_pd']):
            if name != 'velocity_scale':
                inputs['synthetic__'+name] = d[name]
    scale = summary['sound_speed']*summary['frame_rate_hz']/(4*np.pi*summary['center_frequency'])*1e3
    inputs['synthetic__velocity_scale'] = np.asarray(scale)
    with np.load(a.base/'color_doppler_inputs.npz') as d:
        color = {key:inputs[key] if key.startswith('synthetic__') else d[key] for key in d.files}
    for key,value in color.items():
        inputs.setdefault(key,value)
    sources = json.loads((a.base/'color_doppler_profile_sources.json').read_text())
    sources['synthetic'] = {'run':'simus_direction','solver':truth['solver'],
                            'source_arrays_sha256':sha256(a.arrays),
                            'RF_sha256':truth['RF_sha256'],
                            'map_lateral_step_um':2,'profile_lateral_step_um':2,
                            'added_fields':['profile_phase','profile_pd']}
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'presentation_inputs.npz', **inputs)
    np.savez_compressed(a.out/'color_doppler_inputs.npz', **color)
    (a.out/'color_doppler_profile_sources.json').write_text(json.dumps(sources,indent=2)+'\n',encoding='utf-8')
    plots.synthetic(inputs,a.out)
    plots.write_conventional_profiles(inputs,a.out)
    print('Collected SIMUS Figure 4 and conventional profile inputs; other source arrays are retained.')


if __name__ == '__main__':
    main()
