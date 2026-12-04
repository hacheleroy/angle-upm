"""Narrowband point-target model used for the theory section of the paper.

Per-angle response of a point target at lateral offset dx:
    B_k(dx) = A_k exp(-i k0 (dx - shift) sin(theta_k)) exp(i k0 dz (1 + cos theta_k))
Receive-domain reference: element angles alpha_n seen from the pixel.
"""

from __future__ import annotations

import numpy as np

from .core import upm_phase_sums

C0 = 1540.0


def angle_UZ(dx, th_deg, f0, amp=None, ph=None, shift=0.0, dz=0.0):
    """U and Z_theta versus lateral offset dx [m] for steering angles th_deg."""
    k0 = 2 * np.pi * f0 / C0
    th = np.deg2rad(np.asarray(th_deg, float))
    amp = np.ones_like(th) if amp is None else np.asarray(amp, float)
    ph = np.zeros_like(th) if ph is None else np.asarray(ph, float)
    B = (amp * np.exp(1j * ph) * np.exp(-1j * k0 * (np.asarray(dx)[:, None] - shift) * np.sin(th))
         * np.exp(1j * k0 * dz * (1 + np.cos(th))))
    return B.sum(1), (B * np.sign(th)).sum(1)


def receive_UZ(dx, depth, aperture, n_el, f0, shift=0.0, dz=0.0):
    """U and Z_rx for a uniform receive aperture with a half-aperture sign split."""
    k0 = 2 * np.pi * f0 / C0
    xn = np.linspace(-aperture / 2, aperture / 2, n_el)
    sa = xn / np.sqrt(xn ** 2 + depth ** 2)
    B = np.exp(-1j * k0 * (np.asarray(dx)[:, None] - shift) * sa) * np.exp(1j * 2 * k0 * dz)
    return B.sum(1), (B * np.sign(xn)).sum(1)


def sigma_angles(th_deg, amp=None):
    """Amplitude-weighted mean |sin theta| (broadside counts in the denominator)."""
    th = np.deg2rad(np.asarray(th_deg, float))
    amp = np.ones_like(th) if amp is None else np.abs(np.asarray(amp, float))
    return float(np.sum(amp * np.abs(np.sin(th))) / np.sum(amp))


def gate_width_prediction(c, dphi, f0, sigma):
    """W = 2c tan(|dphi|/2) / (k0 sigma)  [m]."""
    k0 = 2 * np.pi * f0 / C0
    return 2 * c * np.tan(np.abs(dphi) / 2) / (k0 * sigma)


def pair_output(U1, Z1, U2, Z2, c):
    """UPM output of one frame pair from fields at frames n and n+1 (1-D arrays)."""
    U = np.stack([U1, U2], axis=-1)
    Z = np.stack([Z1, Z2], axis=-1)
    return upm_phase_sums(U, Z, c)["UPM"]


def gate_support(dx, P):
    on = np.abs(P) > np.pi
    return (dx[on].min(), dx[on].max()) if on.any() else (np.nan, np.nan)
