"""Regression tests for failures concealed by the original mach-only check."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from validate_mach_angle_upm import synthetic_direction_failures, synthetic_groups


def row():
    return dict(target_x_mm=[-.8], expected_toward_positive_sign=-1, kasai_sign=-1,
                upm_sign=-1, kasai_sign_at_upm_peak=-1,
                upm_peak_pd_fraction_of_global=.3, pd_peak_fraction_of_global=.4)


def test_wrong_repo_das_sign_is_not_hidden_by_passing_mach():
    groups = {'mach': [row()], 'repo_das': [row()]}
    groups['repo_das'][0]['upm_sign'] = 1
    failures = synthetic_direction_failures(groups)
    assert [(f['beamformer'], f['check']) for f in failures] == [('repo_das', 'UPM sign')]


def test_same_pixel_phase_and_power_are_checked():
    groups = {'mach': [row()], 'repo_das': [row()]}
    groups['repo_das'][0].update(kasai_sign_at_upm_peak=1, upm_peak_pd_fraction_of_global=1e-5)
    failures = synthetic_direction_failures(groups)
    assert {f['check'] for f in failures} == {'Kasai sign at UPM peak', 'PD support at UPM peak'}
    assert all(f['beamformer'] == 'repo_das' for f in failures)


def test_all_reported_beamformers_must_pass():
    assert synthetic_direction_failures({'mach': [row()], 'repo_das': [row()]}) == []
    groups = {'mach': [row()], 'repo_das': [row()], 'additional_backend': [row()]}
    groups['additional_backend'][0]['upm_sign'] = 0
    assert synthetic_direction_failures(groups)[0]['beamformer'] == 'additional_backend'


def test_group_summary_records_the_actual_selected_upm_pixel():
    x, z = np.array([-.8, .4, 1.2, 1.32])*1e-3, np.array([10.9, 11., 11.2])*1e-3
    meta = {'frame_rate_hz': 1000., 'targets': [
        dict(x0=float(px), z0=.011, vx=0., vz=.008 if i != 1 else -.006)
        for i, px in enumerate(x)]}
    phase = np.full((4, 3), -1.)
    phase[1] = 1.
    power = np.ones((4, 3))
    upm = np.full((4, 3), -.2)
    upm[1] = .2
    power[0, 1] = 10.
    upm[0, 0] = -.8
    power[0, 0] = 1e-5
    result = synthetic_groups(x, z, (phase, power, upm), meta, 2)[0]
    assert result['pd_peak_z_mm'] == 11.
    assert result['upm_peak_z_mm'] == 10.9
    assert np.isclose(result['upm_peak_pd_fraction_of_global'], 1e-6)
    assert result['nearest_target_sample_distance_um'] == 0.
