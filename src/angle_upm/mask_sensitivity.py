"""Descriptive AUC stratification inside a fixed power-Doppler flow mask."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def core_mask(flow, *, pixels=None, radius_um=None, spacing_um=None):
    """Erode a mask in pixels or by physical distance to non-flow pixel centres.

    Pixel erosion uses a 3-by-3 square. Physical erosion uses a Euclidean
    distance transform with the supplied axis spacings. Outside the image is
    non-flow for both definitions. Neither definition identifies vessel truth.
    """
    flow = np.asarray(flow, dtype=bool)
    if flow.ndim != 2 or (pixels is None) == (radius_um is None):
        raise ValueError('Supply a 2D mask and exactly one erosion definition')
    if pixels is not None:
        if int(pixels) != pixels or pixels < 0:
            raise ValueError('Pixel erosion must be a nonnegative integer')
        return flow.copy() if pixels == 0 else binary_erosion(flow, np.ones((3,3),bool), iterations=int(pixels), border_value=0)
    if radius_um < 0 or spacing_um is None or len(spacing_um) != 2 or min(spacing_um) <= 0:
        raise ValueError('Physical erosion requires a nonnegative radius and positive axis spacings')
    distances = distance_transform_edt(np.pad(flow,1,constant_values=False), sampling=spacing_um)[1:-1,1:-1]
    return flow & (distances > radius_um)


def twice_u_counts(positive_scores, background_scores):
    """For each positive pixel, count 2*background-lower + background-tied.

    The integer values preserve exact tie handling. Conditional AUC on any
    subset is their mean divided by twice the unchanged background count.
    """
    pos, neg = np.ravel(positive_scores), np.ravel(background_scores)
    if not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError('Scores must be finite')
    ordered = np.sort(neg)
    counts = np.searchsorted(ordered,pos,side='left') + np.searchsorted(ordered,pos,side='right')
    return counts.astype(np.uint16 if 2*len(neg) <= 65535 else np.uint32)


def auc_from_counts(counts, n_background):
    counts = np.asarray(counts)
    if counts.size == 0 or n_background == 0:
        return None
    if n_background < 0 or np.any(counts > 2*n_background):
        raise ValueError('Invalid background count or U-statistic counts')
    return float(np.mean(counts,dtype=np.float64)/(2*n_background))
