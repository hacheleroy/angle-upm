"""Profile analysis: peak detection, -6 dB widths and matching to a reference.

Same conventions as angle_domain_NSI/src/trace_width_analysis.py: peaks with a
prominence of 6 dB, minimum separation 0.2 mm and height above -25 dB; widths
measured between linearly interpolated -6 dB crossings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass
class Peak:
    x_mm: float
    level_db: float
    width_mm: float


def to_db(profile, floor_db: float = -80.0):
    p = np.abs(np.asarray(profile, dtype=float))
    m = p.max()
    if m <= 0:
        return np.full(p.shape, floor_db)
    with np.errstate(divide="ignore"):
        d = 20 * np.log10(p / m)
    return np.maximum(d, floor_db)


def _crossing(x, y, i0, i1, level):
    if y[i1] == y[i0]:
        return float(x[i0])
    return float(x[i0] + (level - y[i0]) * (x[i1] - x[i0]) / (y[i1] - y[i0]))


def peak_widths_db(x_mm, profile_db, prominence_db=6.0, min_distance_mm=0.2, min_height_db=-25.0):
    x = np.asarray(x_mm, float)
    y = np.asarray(profile_db, float)
    dist = max(1, int(round(min_distance_mm / float(np.median(np.diff(x))))))
    idx, _ = find_peaks(y, prominence=prominence_db, distance=dist, height=min_height_db)
    peaks = []
    for p in idx:
        level = y[p] - 6.0
        left = p
        while left > 0 and y[left] > level:
            left -= 1
        right = p
        while right < y.size - 1 and y[right] > level:
            right += 1
        if y[left] > level or y[right] > level:
            continue
        xl = _crossing(x, y, left, left + 1, level)
        xr = _crossing(x, y, right - 1, right, level)
        peaks.append(Peak(float(x[p]), float(y[p]), xr - xl))
    return peaks


def match(reference, target, tol_mm=0.15):
    """One-to-one nearest matching; returns list of (ref_index, target_index)."""
    pairs = sorted(((abs(r.x_mm - t.x_mm), i, j) for i, r in enumerate(reference)
                    for j, t in enumerate(target) if abs(r.x_mm - t.x_mm) <= tol_mm))
    used_r, used_t, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_r and j not in used_t:
            used_r.add(i)
            used_t.add(j)
            out.append((i, j))
    return sorted(out)
