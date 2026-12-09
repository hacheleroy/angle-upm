"""Check independent peak scoring and held-out detector selection."""
import importlib.util
from pathlib import Path

import numpy as np

from angle_upm.validation import score_target_profile

spec = importlib.util.spec_from_file_location('froc', Path(__file__).resolve().parents[1] / 'scripts/analyze_simus_froc.py')
froc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(froc)


def test_cached_scoring_matches_public_detector_across_thresholds():
    rng = np.random.default_rng(731)
    x = np.arange(-300., 302., 2.)
    y = (np.exp(-((x + 60) / 12)**2) + .6 * np.exp(-((x - 60) / 12)**2)
         - .3 * np.exp(-((x - 170) / 10)**2) + rng.normal(0, .08, len(x)))
    thresholds = rng.uniform(0, .8, (160, 2))
    values = froc.profile_scores(x, y, np.array([-60., 60.]), thresholds)
    for observed, (h, p) in zip(values, thresholds):
        r = score_target_profile(x, y, [-60., 60.], height=h, prominence=p)
        resolved = r['matched_targets'] == 2 and r['valley_fraction'] <= .5
        np.testing.assert_array_equal(observed, [r['matched_targets'], r['false_peaks'],
                                      r['wrong_direction_peaks'], int(resolved), int(r['correctly_separated'])])


def test_budget_selection_excludes_the_held_out_noise_field():
    # Two possible detectors: train favors the sensitive one at budget 0.5;
    # the held-out field deliberately has many false responses at that detector.
    counts = np.array([[[2, 0, 0, 1, 1], [0, 0, 0, 0, 0]],
                       [[2, 1, 0, 1, 0], [0, 0, 0, 0, 0]],
                       [[0, 10, 0, 0, 0], [0, 0, 0, 0, 0]]])
    thresholds = np.array([[.1, .05], [2., 2.]])
    training = np.array([True, True, False])
    assert froc.choose(counts, thresholds, training, .5) == 0
    counts[-1] = [[0, 1000, 0, 0, 0], [2, 0, 0, 1, 1]]
    assert froc.choose(counts, thresholds, training, .5) == 0
    assert froc.choose(counts, thresholds, training, 0.) == 1
