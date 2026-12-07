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


def auc(pos, neg) -> float:
    """Area under the ROC curve for scores pos (positives) vs neg (negatives), ties averaged."""
    from scipy.stats import rankdata
    pos, neg = np.ravel(pos), np.ravel(neg)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def detection_metrics(m, pd_db, phase, flow_db: float = -20.0, background_db: float = -35.0):
    """How well a UPM map m separates flow from background.

    flow = PD > flow_db, background = PD < background_db (dB re. the PD maximum).
    flow_bg_ratio : mean |m| in flow / mean |m| in background
    signed_cnr    : mean of -sign(Kasai phase) * m in flow / std of m in background
                    (direction-consistent signal over the background fluctuation)
    auc           : ROC area of |m| for flow vs background pixels
    """
    m, pd_db, phase = (np.ravel(a) for a in (m, pd_db, phase))
    flow, bg = pd_db > flow_db, pd_db < background_db
    if not flow.any() or not bg.any():
        return {"flow_bg_ratio": None, "signed_cnr": None, "auc": None}
    bg_abs, bg_std = np.mean(np.abs(m[bg])), np.std(m[bg])
    return {
        "flow_bg_ratio": float(np.mean(np.abs(m[flow])) / bg_abs) if bg_abs > 0 else None,
        "signed_cnr": float(np.mean(-np.sign(phase[flow]) * m[flow]) / bg_std) if bg_std > 0 else None,
        "auc": auc(np.abs(m[flow]), np.abs(m[bg])),
    }


def vessel_widths(x_mm, profile, pd_peaks, signs=None, window_mm: float = 0.3, min_snr: float = 5.0):
    """Width of the UPM profile around each power-Doppler vessel.

    profile: signed UPM profile; signs: expected sign of UPM for each vessel
    (-sign of its Kasai phase), default +1. For each PD peak the
    direction-corrected maximum within +-window_mm is compared with the
    background fluctuation (MAD-based std of the profile outside all vessel
    windows); the vessel is 'resolved' if that ratio is at least min_snr, and
    its width is the full width at half maximum of the lobe around the maximum.
    """
    x = np.asarray(x_mm, float)
    m = np.asarray(profile, float)
    signs = np.ones(len(pd_peaks)) if signs is None else np.asarray(signs, float)
    outside = np.ones(x.size, bool)
    for p in pd_peaks:
        outside &= np.abs(x - p.x_mm) > window_mm
    ref = m[outside] if outside.sum() > 10 else m
    bg = 1.4826 * np.median(np.abs(ref - np.median(ref)))
    rows = []
    for p, sg in zip(pd_peaks, signs):
        win = np.flatnonzero(np.abs(x - p.x_mm) <= window_mm)
        if win.size < 3:
            continue
        s = (sg if sg != 0 else 1.0) * m
        i = win[np.argmax(s[win])]
        peak = s[i]
        snr = float(peak / bg) if bg > 0 else float("inf")
        row = {"x_pd_mm": float(p.x_mm), "pd_width_mm": float(p.width_mm), "x_upm_mm": float(x[i]),
               "peak_to_bg": snr, "resolved": bool(snr >= min_snr), "width_mm": None}
        if row["resolved"]:
            half = peak / 2.0
            left, right = i, i
            while left > win[0] and s[left] > half:
                left -= 1
            while right < win[-1] and s[right] > half:
                right += 1
            if s[left] <= half and s[right] <= half:
                row["width_mm"] = _crossing(x, s, right - 1, right, half) - _crossing(x, s, left, left + 1, half)
        rows.append(row)
    return rows


def track_offsets(x_mm, z_mm, pd_db, phase, maps, window_mm: float = 0.3, z_lim_mm=(3.0, 15.0),
                  min_db: float = -15.0, prominence_db: float = 6.0, min_distance_mm: float = 0.2):
    """Lateral offset of each UPM map's peak from the power-Doppler peak, row by row.

    For every depth row within z_lim_mm, power-Doppler peaks above min_db are found;
    for each, the direction-corrected maximum (-sign(Kasai phase) * m) of every map
    in ``maps`` (dict name -> (nx, nz) array) within +-window_mm gives an offset.
    Returns (rows, offsets): rows is an array (n, 2) of (x_pd, z) in mm and
    offsets a dict name -> array (n,) in mm.
    """
    from scipy.signal import find_peaks
    x, z = np.asarray(x_mm, float), np.asarray(z_mm, float)
    dist = max(1, int(round(min_distance_mm / float(np.median(np.diff(x))))))
    rows, offs = [], {k: [] for k in maps}
    for iz in np.flatnonzero((z >= z_lim_mm[0]) & (z <= z_lim_mm[1])):
        pk, _ = find_peaks(pd_db[:, iz], height=min_db, prominence=prominence_db, distance=dist)
        for i in pk:
            idx = np.flatnonzero(np.abs(x - x[i]) <= window_mm)
            sg = -np.sign(phase[i, iz]) or 1.0
            rows.append((x[i], z[iz]))
            for k, m in maps.items():
                offs[k].append(x[idx[np.argmax(sg * m[idx, iz])]] - x[i])
    return np.asarray(rows).reshape(-1, 2), {k: np.asarray(v) for k, v in offs.items()}
