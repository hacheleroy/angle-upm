"""Ultrasound phase microscopy (UPM) operations, receive- and angle-domain.

All functions accept NumPy or CuPy arrays and use the namespace of their input.

Conventions
-----------
Fields are stored as Casorati matrices of shape (n_voxels, n_frames).
Given a reference field U and a null field Z, the three UPM fields are

    S_zm = Z,   S_dc1 = Z + c U,   S_dc2 = -Z + c U.

The phase sums follow the Methods of Kou et al. (arXiv:2505.21384v3,
16 March 2026; this product ordering is already present in v1, 27 May 2025):

    P1 = sum_n arg(S_dc1^n (-S_dc2^{n+1})^*)
    P2 = sum_n arg(S_dc2^n (-S_dc1^{n+1})^*)
    P3 = sum_n arg(S_dc1^n ( S_zm^{n+1})^*)
    P4 = sum_n arg(S_dc2^n (-S_zm^{n+1})^*)
    P_UPM = (P3 + P4) - (P1 + P2)

The Research Square version (doi:10.21203/rs.3.rs-9488223/v1) conjugates frame
n instead of n+1 and uses P_PreA - P_PreB. Its P1, P2 are the negatives of the
arXiv P2, P1, but its P3, P4 pair the DC fields of frame n+1 with the null field
of frame n (the reverse of the arXiv ordering). The two conventions therefore
give the same output in the point-target model (Z in quadrature with U and a
common inter-frame phase) but differ in general, e.g. with noise, several
scatterers or lateral motion (see tests/test_core.py). Both are implemented.

For a single moving scatterer, each frame pair contributes
-2*pi*sgn(dphi) where 2*eps < |dphi| (|dphi| < pi/2), with
eps = arctan(|Z| / (c |U|)) and dphi the lag-one Doppler phase of U.
"""

from __future__ import annotations

import numpy as np


def get_xp(*arrays):
    """Return cupy if any input is a CuPy array, else numpy."""
    for a in arrays:
        mod = type(a).__module__
        if mod.startswith("cupy"):
            import cupy

            return cupy
    return np


def sign_weights(angles_deg, atol_deg: float = 1e-3) -> np.ndarray:
    """Zero-sum angular weights sign(theta); broadside gets 0.

    Raises if the angle set is not symmetric (pairs +theta/-theta).
    """
    a = np.asarray(angles_deg, dtype=float).ravel()
    if not np.allclose(np.sort(a), -np.sort(a)[::-1], atol=atol_deg):
        raise ValueError("Angle-UPM with sign(theta) requires symmetric +/- angle pairs.")
    w = np.sign(a)
    w[np.abs(a) <= atol_deg] = 0.0
    return w.astype(np.float32)


def angle_fields(per_angle, angles_deg, angle_axis: int = 1):
    """Return (U, Z_theta) from per-angle complex images.

    per_angle: complex array with the angle axis at ``angle_axis``.
    """
    xp = get_xp(per_angle)
    w = xp.asarray(sign_weights(angles_deg))
    U = per_angle.sum(axis=angle_axis)
    Z = xp.tensordot(per_angle, w, axes=([angle_axis], [0]))
    return U, Z


def upm_fields(U, Z, c: float):
    """(S_zm, S_dc1, S_dc2) = (Z, Z + cU, -Z + cU)."""
    return Z, Z + c * U, -Z + c * U


def upm_phase_sums(U, Z, c: float, time_axis: int = -1):
    """Return dict with P1..P4, PreA, PreB and P_UPM (radians), summed over frames.

    U, Z: complex arrays with frames along ``time_axis``.
    """
    xp = get_xp(U, Z)
    U = xp.moveaxis(U, time_axis, -1)
    Z = xp.moveaxis(Z, time_axis, -1)
    S0, S1, S2 = upm_fields(U, Z, c)
    a, b = slice(None, -1), slice(1, None)
    P1 = xp.angle(S1[..., a] * xp.conj(-S2[..., b])).sum(-1)
    P2 = xp.angle(S2[..., a] * xp.conj(-S1[..., b])).sum(-1)
    P3 = xp.angle(S1[..., a] * xp.conj(S0[..., b])).sum(-1)
    P4 = xp.angle(S2[..., a] * xp.conj(-S0[..., b])).sum(-1)
    pre_a, pre_b = P1 + P2, P3 + P4
    return {"P1": P1, "P2": P2, "P3": P3, "P4": P4,
            "PreA": pre_a, "PreB": pre_b, "UPM": pre_b - pre_a}


def upm_rs_convention(U, Z, c: float, time_axis: int = -1):
    """P_UPM with the Research Square convention (frame n+1 unconjugated, PreA-PreB)."""
    xp = get_xp(U, Z)
    U = xp.moveaxis(U, time_axis, -1)
    Z = xp.moveaxis(Z, time_axis, -1)
    S0, S1, S2 = upm_fields(U, Z, c)
    a, b = slice(None, -1), slice(1, None)
    P1 = xp.angle(S1[..., b] * xp.conj(-S2[..., a])).sum(-1)
    P2 = xp.angle(S2[..., b] * xp.conj(-S1[..., a])).sum(-1)
    P3 = xp.angle(S1[..., b] * xp.conj(S0[..., a])).sum(-1)
    P4 = xp.angle(S2[..., b] * xp.conj(-S0[..., a])).sum(-1)
    return (P1 + P2) - (P3 + P4)


def lr_fields(U, Z, B0=None):
    """Left and right group sums from U = B_L + B_0 + B_R and Z = B_R - B_L.

    Angle domain: B_L, B_R are the sums over negative / positive steering angles
    and B_0 the 0-degree image (sign weight 0). Receive domain: the two
    half-aperture sums, B0 = None.
    """
    rest = U if B0 is None else U - B0
    return (rest - Z) / 2, (rest + Z) / 2


def lr_correlation(U, Z, B0=None, time_axis: int = -1):
    """Lag-0 cross-correlation sum_t B_R B_L^* (its phase is the right-minus-left phase)."""
    xp = get_xp(U, Z)
    BL, BR = lr_fields(U, Z, B0)
    return (xp.moveaxis(BR, time_axis, -1) * xp.conj(xp.moveaxis(BL, time_axis, -1))).sum(-1)


def phase_balance(U, Z, B0, phasor, time_axis: int = -1):
    """Remove a right-minus-left phase difference delta = arg(phasor) from (U, Z).

    The right group is rotated by -delta/2 and the left one by +delta/2, so the
    null of Z returns to where the two groups are in phase. ``phasor`` has one
    complex value per voxel (any magnitude); U and Z keep their frame axis.
    Returns the corrected (U, Z).
    """
    xp = get_xp(U, Z)
    h = xp.asarray(phasor)
    h = h / xp.maximum(xp.abs(h), 1e-30)
    h = xp.sqrt(h)                                   # e^{i delta/2}
    h = xp.expand_dims(h, time_axis)
    BL, BR = lr_fields(U, Z, B0)
    BL, BR = BL * h, BR * xp.conj(h)
    U2 = BL + BR if B0 is None else BL + BR + B0
    return U2, BR - BL


def svd_temporal_projector(M, low: int, high: int):
    """Temporal projector P (n_frames x n_frames) of an SVD clutter filter.

    The filtered Casorati matrix is M @ P, i.e. singular components [low, high)
    are kept, matching ``S[:low] = 0; S[high:] = 0`` in doppler_mbtrace.py.
    Because P acts on time only, applying it to U and Z preserves the
    structure S_dc1 = Z + cU after filtering.
    """
    xp = get_xp(M)
    _, _, Vt = xp.linalg.svd(M, full_matrices=False)
    n = Vt.shape[0]
    keep = xp.zeros(n, dtype=M.real.dtype)
    keep[low:min(high, n)] = 1.0
    Vk = Vt * keep[:, None]
    return xp.conj(Vk).T @ Vk


def kasai(U, time_axis: int = -1):
    """Lag-one autocorrelation phase (rad) and power of a clutter-filtered field."""
    xp = get_xp(U)
    U = xp.moveaxis(U, time_axis, -1)
    r1 = (U[..., 1:] * xp.conj(U[..., :-1])).sum(-1)
    power = (xp.abs(U) ** 2).sum(-1)
    return xp.angle(r1), power


def closed_form_gate(eps, dphi):
    """Closed-form per-pair UPM output (any |dphi| < pi)."""
    eps = np.asarray(eps, dtype=float)
    dphi = np.asarray(dphi, dtype=float)
    ad = np.abs(dphi)
    return -2 * np.pi * np.sign(dphi) * ((2 * eps < ad).astype(float) - (ad > np.pi / 2 + eps).astype(float))
