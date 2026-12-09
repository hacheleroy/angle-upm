"""Known-coordinate point-target scoring, independent of Doppler-derived masks."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def score_target_profile(x_um, response, truth_um, *, height, prominence,
                         minimum_peak_distance_um=20.0,
                         maximum_error_um=20.0, valley_fraction=0.5):
    """Score signed response peaks with one-to-one ground-truth assignment.

    A pair is correctly separated when both positions are recovered within
    min(maximum_error_um, separation/4), the intervening valley is at most
    valley_fraction of the weaker peak, and no other peaks pass the detector.
    The detector is applied before matching to the known positions.
    """
    x = np.asarray(x_um, float)
    y = np.asarray(response, float)
    truth = np.asarray(truth_um, float)
    if x.ndim != 1 or y.shape != x.shape or x.size < 3 or not np.all(np.diff(x) > 0):
        raise ValueError('A profile needs a strictly increasing, one-dimensional grid.')
    dx = float(np.median(np.diff(x)))
    distance = max(1, int(np.ceil(minimum_peak_distance_um / dx - 1e-7)))
    candidates, _ = find_peaks(y, height=height, prominence=prominence, distance=distance)
    wrong, _ = find_peaks(-y, height=height, prominence=prominence, distance=distance)
    tolerance = float(maximum_error_um)
    if len(truth) > 1:
        tolerance = min(tolerance, float(np.min(np.diff(np.sort(truth)))) / 4)
    matches = []
    if len(truth) and len(candidates):
        error = np.abs(truth[:, None] - x[candidates][None, :])
        cost = np.full((len(truth), len(candidates) + len(truth)), 1000.0)
        cost[:, :len(candidates)] = np.where(error <= tolerance + 1e-8, error, 1e9)
        rows, columns = linear_sum_assignment(cost)
        matches = [(int(i), int(candidates[j]), float(error[i, j]))
                   for i, j in zip(rows, columns) if j < len(candidates) and error[i, j] <= tolerance + 1e-8]
    valley = None
    if len(truth) == 2 and len(matches) == 2:
        left, right = sorted(match[1] for match in matches)
        valley = float(np.min(y[left:right + 1]) / min(y[left], y[right]))
    false_peaks = len(candidates) - len(matches)
    separated = (len(truth) == 2 and len(matches) == 2 and false_peaks == 0
                 and len(wrong) == 0 and valley is not None and valley <= valley_fraction)
    return dict(detected_peaks=len(candidates), matched_targets=len(matches),
                false_peaks=int(false_peaks), wrong_direction_peaks=len(wrong),
                localization_tolerance_um=tolerance,
                localization_mae_um=float(np.mean([match[2] for match in matches])) if matches else None,
                localization_max_error_um=max((match[2] for match in matches), default=None),
                valley_fraction=valley, correctly_separated=bool(separated),
                peak_positions_um=x[candidates].tolist())
