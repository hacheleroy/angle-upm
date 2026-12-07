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


def rf_to_zea_subset(rf, acq: Acquisition, path, frame_rate: float = 1000.0, decim: int = 4,
                     q_skew: bool = True, source: str = "synthetic/ulmshare-like"):
    """Write synthetic RF (samples, elements, angles, frames) as a Verasonics-like IQ zea subset.

    Baseband b = analytic(RF) exp(-i w t), low-passed to the IQ band and decimated by ``decim``
    (decim = 4 with fs = 4 fc gives BS100BW-like IQ at fs = fc). With q_skew, Q is taken a
    quarter period after I, as in Verasonics BS modes (one sample at 4 fc). Transmit
    description in zea form: t0_delays (first element fires at 0), initial_times 0, t_peak 0.
    """
    import h5py
    import json

    from .beamform import Demodulator

    n_s, n_el, n_a, n_t = rf.shape
    dem = Demodulator(n_s, acq, np)
    fs_iq = acq.fs / decim
    f = np.fft.fftfreq(n_s, 1.0 / acq.fs)
    keep = (np.abs(f) < fs_iq / 2)[:, None, None]
    n_ax = n_s // decim
    raw = np.zeros((n_t, n_a, n_ax, n_el, 2), np.float32)
    for t in range(n_t):
        b = np.fft.ifft(np.fft.fft(dem(rf[:, :, :, t]), axis=0) * keep, axis=0)   # (n_s, el, a)
        i_part = b[0:n_ax * decim:decim].real
        q_part = b[(1 if q_skew else 0):n_ax * decim:decim][:n_ax].imag
        raw[t, :, :, :, 0] = np.transpose(i_part, (2, 0, 1))
        raw[t, :, :, :, 1] = np.transpose(q_part, (2, 0, 1))
    xe = element_x(acq).astype(float)
    ang = np.deg2rad(np.asarray(acq.angles_deg, float))
    t0 = np.outer(np.sin(ang), xe) / acq.c0
    t0 -= t0.min(axis=1, keepdims=True)
    with h5py.File(path, "w") as g:
        g.create_dataset("raw_data", data=raw, chunks=(1,) + raw.shape[1:])
        s = g.create_group("scan")
        for k, v in dict(sampling_frequency=fs_iq, center_frequency=acq.fc, demodulation_frequency=acq.fc,
                         sound_speed=acq.c0, polar_angles=ang, t0_delays=t0, initial_times=np.zeros(n_a),
                         tx_apodizations=np.ones((n_a, n_el)), t_peak=np.zeros(n_a),
                         focus_distances=np.zeros(n_a), transmit_origins=np.zeros((n_a, 3))).items():
            s.create_dataset(k, data=np.asarray(v, np.float32))
        p = g.create_group("probe")
        p.create_dataset("probe_geometry", data=np.c_[xe, np.zeros(n_el), np.zeros(n_el)].astype(np.float32))
        g.attrs["source"] = source
        g.attrs["first_frame"] = 0
        g.attrs["custom"] = json.dumps({"frame_rate_hz": str(frame_rate)})
    return path
