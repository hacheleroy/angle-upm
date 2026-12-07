"""Synthetic MBTrace-like plane-wave RF data for testing the pipeline.

Point scatterers, Gaussian-modulated pulse, the same transmit/receive delay model
as the beamformer (so that a scatterer focuses exactly at its position).
Static tissue scatterers provide clutter for the SVD filter; moving point targets
mimic microbubbles travelling mostly axially.
"""

from __future__ import annotations

import numpy as np

from .beamform import Acquisition, element_x, plane_tx_delay


def _add_echoes(rf_k, tau, amp, acq: Acquisition, n_cycles: float = 1.5, half_window: int = 24):
    """Add Gaussian-modulated pulses at delays tau (n_scat, n_el) into rf_k (samples, n_el)."""
    n_s = rf_k.shape[0]
    sigma_t = n_cycles / acq.fc / 2.355  # FWHM of the envelope ~ n_cycles periods
    centre = tau * acq.fs
    base = np.floor(centre).astype(int)
    offs = np.arange(-half_window, half_window + 1)
    n_el = tau.shape[1]
    for j in range(tau.shape[0]):
        idx = base[j][None, :] + offs[:, None]            # (win, n_el)
        valid = (idx >= 0) & (idx < n_s)
        t = (idx - centre[j][None, :]) / acq.fs
        p = amp[j] * np.exp(-0.5 * (t / sigma_t) ** 2) * np.cos(2 * np.pi * acq.fc * t)
        cols = np.broadcast_to(np.arange(n_el)[None, :], idx.shape)
        np.add.at(rf_k, (idx[valid], cols[valid]), p[valid])


def make_rf(acq: Acquisition, n_frames: int, frame_rate: float, targets, n_tissue: int = 150,
            tissue_amp: float = 20.0, noise: float = 0.02, n_samples: int = 1600, seed: int = 0,
            fov_x=(-3e-3, 3e-3), fov_z=(8e-3, 14e-3), tx_delay_error_s=None):
    """Return rf (samples, elements, angles, frames) float32 and the target trajectories.

    targets: list of dicts with keys x0, z0 [m], vx, vz [m/s], amp.
    tx_delay_error_s: optional per-angle transmit delay error [s] that the
    beamformer does not know about (to test phase calibration).
    """
    rng = np.random.default_rng(seed)
    xe = element_x(acq)
    angles = np.deg2rad(np.asarray(acq.angles_deg, dtype=float))
    n_a = len(angles)
    rf = np.zeros((n_samples, acq.n_elements, n_a, n_frames), dtype=np.float32)

    err = np.zeros(n_a) if tx_delay_error_s is None else np.asarray(tx_delay_error_s, dtype=float)

    def delays(xs, zs, ang):
        k = int(np.argmin(np.abs(angles - ang)))
        tx = plane_tx_delay(xs.astype(np.float32), zs.astype(np.float32), ang, acq) + err[k]
        rx = np.hypot(xs[:, None] - xe[None, :], zs[:, None]) / acq.c0
        return tx[:, None] + rx

    tx_ = rng.uniform(*fov_x, n_tissue)
    tz_ = rng.uniform(*fov_z, n_tissue)
    ta_ = tissue_amp * rng.standard_normal(n_tissue)
    static = np.zeros((n_samples, acq.n_elements, n_a), dtype=np.float64)
    for k, ang in enumerate(angles):
        _add_echoes(static[:, :, k], delays(tx_, tz_, ang), ta_, acq)

    traj = []
    for f in range(n_frames):
        t = f / frame_rate
        xs = np.array([tg["x0"] + tg["vx"] * t for tg in targets])
        zs = np.array([tg["z0"] + tg["vz"] * t for tg in targets])
        amps = np.array([tg["amp"] for tg in targets], dtype=float)
        traj.append(np.stack([xs, zs], axis=1))
        frame = static.copy()
        for k, ang in enumerate(angles):
            _add_echoes(frame[:, :, k], delays(xs, zs, ang), amps, acq)
        frame += noise * rng.standard_normal(frame.shape)
        rf[:, :, :, f] = frame.astype(np.float32)
    return rf, np.asarray(traj)
