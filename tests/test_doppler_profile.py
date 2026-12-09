"""Circular phase profiles must respect wrapping and the conventional PD mask."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('figure_profiles', Path(__file__).resolve().parents[1] / 'scripts/prepare_submission_figures.py')
profiles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profiles)


def test_profile_circular_mean_retains_the_nyquist_branch():
    phase = np.deg2rad([[179., -179., 180.]])
    velocity, count = profiles.conventional_doppler_profile(phase, np.ones_like(phase), 1., 2.)
    np.testing.assert_allclose(np.abs(velocity), [2. * np.pi], atol=1e-12)
    np.testing.assert_array_equal(count, [3])


def test_pd_mask_excludes_weak_rows_and_leaves_empty_positions_as_gaps():
    phase = np.array([[.5, -.9, -.9], [-1., -1., -1.]])
    power = np.array([[1., 1e-5, 1e-5], [1e-5, 1e-5, 1e-5]])
    velocity, count = profiles.conventional_doppler_profile(phase, power, 1., 4.)
    np.testing.assert_array_equal(count, [1, 0])
    np.testing.assert_allclose(velocity[0], 2.)
    assert np.isnan(velocity[1])
