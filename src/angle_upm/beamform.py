"""Plane-wave DAS producing the three fields needed by receive UPM and Angle-UPM.

This mirrors the custom CuPy beamformer of angle_domain_NSI/src/doppler_mbtrace.py
(Open-NSI MBTrace configuration): same demodulation, transmit delays (mach plane
wavefront + t0 offset), receive delays, linear interpolation, F-number dynamic
aperture and receive half-aperture split (ApodGen.m / das_localNSI.m).

For every voxel and frame it returns
    U      : uniform compounded field (standard DAS)
    Z_ang  : angular null field, sum_k sign(theta_k) * B_k
    Z_rx   : receive null field (half-aperture sign split), compounded over angles
    B0     : image of the angle(s) with sign weight 0 (0 degrees), zero if none;
             with U and Z_ang it gives the left/right angle-group sums
Voxels are processed in blocks so that fine grids fit in GPU memory.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .core import sign_weights


@dataclass
class Acquisition:
    """Acquisition geometry. Defaults: Open-NSI MBTrace (RF, L22-14vX, 9 angles +-4 deg).

    For IQ data in zea format (Open-H-RF) set iq=True and give the zea transmit
    description (t0_delays, tx_apodizations, initial_times, t_peak): transmit
    delays are then computed as in zea (first arrival over the firing elements),
    the IQ samples are up-sampled axially by ``upsample`` and phase-rotated with
    ``demod_frequency``.
    """
    fc: float = 15.625e6          # centre frequency [Hz]
    fs: float = 62.5e6            # sampling frequency [Hz] (complex rate for IQ data)
    c0: float = 1481.0            # speed of sound [m/s]
    pitch: float = 0.1e-3         # element pitch [m]
    n_elements: int = 128
    f_number: float = 1.0
    rx_start_s: float = 0.0
    angles_deg: np.ndarray = field(default_factory=lambda: np.linspace(-4.0, 4.0, 9))
    element_positions: np.ndarray | None = None   # element x [m]; default: centred uniform pitch
    iq: bool = False
    demod_frequency: float | None = None
    t0_delays: np.ndarray | None = None           # (n_tx, n_el) element fire times [s]
    tx_apodizations: np.ndarray | None = None     # (n_tx, n_el)
    initial_times: np.ndarray | None = None       # (n_tx,) [s]
    t_peak: float = 0.0                           # transmit waveform peak time [s]
    upsample: int = 1                             # axial up-sampling of IQ data
    q_delay_s: float = 0.0                        # Q sampled this much after I (Verasonics BS modes)
    conj_iq: bool = False


def element_x(acq: Acquisition) -> np.ndarray:
    """Element x positions, centred (identical to mach.io.must.linear_probe_positions)."""
    if acq.element_positions is not None:
        return np.asarray(acq.element_positions, dtype=np.float32)
    x = np.arange(acq.n_elements) * acq.pitch
    return (x - x.mean()).astype(np.float32)


def plane_tx_delay(x, z, angle_rad, acq: Acquisition) -> np.ndarray:
    """Transmit arrival time: mach.wavefront.plane distance / c0 + t0 offset."""
    try:  # use mach when available, for exact parity with the published pipeline
        from mach import wavefront
        pts = np.stack([x, np.zeros_like(x), z], axis=-1).astype(np.float32)
        d = np.array([np.sin(angle_rad), 0.0, np.cos(angle_rad)], dtype=np.float32)
        dist = wavefront.plane(origin_m=np.zeros(3, dtype=np.float32), points_m=pts, direction=d)
        dist = np.asarray(dist)
    except Exception:  # identical formula: dot(points - origin, direction)
        dist = x * np.float32(np.sin(angle_rad)) + z * np.float32(np.cos(angle_rad))
    array_width = (acq.n_elements - 1) * acq.pitch
    t0 = (array_width / (2.0 * acq.c0)) * np.sin(np.abs(angle_rad))
    return (dist / acq.c0 + t0).astype(np.float32)


def receive_aperture(x_pix, z_pix, acq: Acquisition):
    """Dynamic F-number aperture mask and half-aperture sign split (das_localNSI.m)."""
    nc, pitch = acq.n_elements, acq.pitch
    xe = element_x(acq)
    k0 = np.clip(np.round((x_pix - xe[0]) / pitch), 0, nc - 1).astype(np.float64)
    full_width_el = z_pix / (acq.f_number * pitch)
    apr_limit = 2.0 * np.minimum(k0, (nc - 1) - k0)
    apr_size = np.minimum(np.maximum(2.0 * np.round(full_width_el / 2.0), 2.0), apr_limit)
    half = apr_size / 2.0
    left_half = k0 < (nc / 2.0)
    lo0 = np.clip(np.where(left_half, k0 - half, k0 - half + 1.0), 0, nc - 1)
    hi0 = np.clip(np.where(left_half, k0 + half - 1.0, k0 + half), 0, nc - 1)
    el = np.arange(nc, dtype=np.float64)[None, :]
    aperture_ok = (el >= lo0[:, None]) & (el <= hi0[:, None])
    mid = lo0 + half
    sign = (2.0 * (el >= mid[:, None]) - 1.0).astype(np.float32)
    return aperture_ok, sign


class IQPrep:
    """IQ frames: optional Q-delay correction and conjugation, then FFT up-sampling along depth.

    The time of sample m after up-sampling by U is m / (U fs), as before.
    """

    def __init__(self, n_samples: int, acq: Acquisition, xp):
        self.xp, self.n, self.U, self.conj = xp, n_samples, max(1, int(acq.upsample)), bool(acq.conj_iq)
        self.qshift = None
        if acq.q_delay_s:
            f = np.fft.fftfreq(n_samples, 1.0 / acq.fs)
            self.qshift = xp.asarray(np.exp(-2j * np.pi * f * acq.q_delay_s).astype(np.complex64))[:, None, None]

    def __call__(self, frame):
        xp = self.xp
        x = xp.asarray(frame).astype(xp.complex64)
        if self.qshift is not None:   # Q[k] = q(kT + d): bring it back to kT
            q = xp.fft.ifft(xp.fft.fft(x.imag, axis=0) * self.qshift, axis=0).real
            x = (x.real + 1j * q).astype(xp.complex64)
        if self.conj:
            x = xp.conj(x)
        if self.U > 1:
            n, h = self.n, (self.n + 1) // 2
            X = xp.fft.fft(x, axis=0)
            Y = xp.zeros((n * self.U,) + x.shape[1:], dtype=xp.complex64)
            Y[:h] = X[:h]
            Y[n * self.U - (n - h):] = X[h:]
            x = (xp.fft.ifft(Y, axis=0) * self.U).astype(xp.complex64)
        return x


class Demodulator:
    """FFT Hilbert transform + carrier removal, as in doppler_mbtrace.py."""

    def __init__(self, n_samples: int, acq: Acquisition, xp):
        self.xp = xp
        h = xp.zeros((n_samples, 1, 1), dtype=xp.float32)
        if n_samples % 2 == 0:
            h[0] = 1.0
            h[n_samples // 2] = 1.0
            h[1:n_samples // 2] = 2.0
        else:
            h[0] = 1.0
            h[1:(n_samples + 1) // 2] = 2.0
        self.h = h
        t = (xp.arange(n_samples, dtype=xp.float32) / acq.fs)[:, None, None]
        self.carrier = xp.exp(-2j * xp.pi * acq.fc * t).astype(xp.complex64)

    def __call__(self, rf_frame):
        xp = self.xp
        F = xp.fft.fft(xp.asarray(rf_frame, dtype=xp.float32), axis=0)
        return (xp.fft.ifft(F * self.h, axis=0) * self.carrier).astype(xp.complex64)


def grid_voxels(x, z):
    """Voxel coordinates of the grid x (lateral) by z (depth), x-major (index = ix * len(z) + iz)."""
    x = np.asarray(x, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    return np.repeat(x, len(z)).astype(np.float32), np.tile(z, len(x)).astype(np.float32)


def lever_arms(acq: Acquisition, z: float, x: float = 0.0):
    """Null slopes sigma of the angle and receive splits: Z/U ~ i k0 sigma dx near a point target.

    sigma_theta = mean_k sign(theta_k) sin(theta_k) over all transmitted angles;
    sigma_rx    = mean over the active aperture of sign_e sin(phi_e) at (x, z).
    The UPM gate width scales as c / sigma, so the two domains have equal gate
    widths when c_ang / sigma_theta = c_rx / sigma_rx.
    """
    ang = np.deg2rad(np.asarray(acq.angles_deg, dtype=float))
    sigma_theta = float(np.mean(sign_weights(acq.angles_deg) * np.sin(ang)))
    ok, sign = receive_aperture(np.array([x], np.float32), np.array([z], np.float32), acq)
    xe = element_x(acq).astype(float)
    sin_phi = (xe - x) / np.hypot(xe - x, z)
    sigma_rx = float(np.mean((sign[0] * sin_phi)[ok[0]]))
    return sigma_theta, sigma_rx


def beamform_fields(rf, x, z, acq: Acquisition, xp=np, block_voxels: int = 8192,
                    max_frames: int | None = None, verbose: bool = True):
    """Beamform U, Z_ang and Z_rx on the grid x (lateral) by z (depth).

    rf: array (samples, elements, angles, frames), real (NumPy, memory map or CuPy).
    Returns a dict of NumPy complex64 Casorati matrices (n_voxels, n_frames),
    with voxels ordered x-major (index = ix * len(z) + iz), as in doppler_mbtrace.py.
    """
    x_pix, z_pix = grid_voxels(x, z)
    return beamform_voxels(rf, x_pix, z_pix, acq, xp=xp, block_voxels=block_voxels,
                           max_frames=max_frames, verbose=verbose)


def beamform_voxels(rf, x_pix, z_pix, acq: Acquisition, xp=np, block_voxels: int = 8192,
                    max_frames: int | None = None, verbose: bool = True):
    """Beamform U, Z_ang and Z_rx at arbitrary voxels (x_pix, z_pix); see beamform_fields."""
    n_s, n_e, n_a, n_t = rf.shape
    if n_e != acq.n_elements or n_a != len(acq.angles_deg):
        raise ValueError(f"RF shape {rf.shape} does not match acquisition settings.")
    if max_frames is not None:
        n_t = min(n_t, int(max_frames))
    x_pix = np.asarray(x_pix, dtype=np.float32)
    z_pix = np.asarray(z_pix, dtype=np.float32)
    n_vox = x_pix.size
    angles_rad = np.deg2rad(np.asarray(acq.angles_deg, dtype=float))
    w_ang = sign_weights(acq.angles_deg)
    xe = element_x(acq)
    if acq.iq:
        prep = IQPrep(n_s, acq, xp)
        fs_eff, n_s = acq.fs * prep.U, n_s * prep.U
        wc = 2.0 * np.pi * (acq.demod_frequency or acq.fc)
    else:
        prep = Demodulator(n_s, acq, xp)
        fs_eff, wc = acq.fs, 2.0 * np.pi * acq.fc
    zea_tx = acq.t0_delays is not None
    if zea_tx:
        t0 = np.asarray(acq.t0_delays, dtype=np.float32)
        apod = (np.ones_like(t0) if acq.tx_apodizations is None else np.asarray(acq.tx_apodizations)) > 0
        t_init = np.zeros(n_a) if acq.initial_times is None else np.asarray(acq.initial_times, dtype=float)
    col = xp.arange(n_e, dtype=xp.int32)[None, :]

    out = {k: np.zeros((n_vox, n_t), dtype=np.complex64) for k in ("U", "Z_ang", "Z_rx", "B0")}
    t_start = time.perf_counter()
    for b0 in range(0, n_vox, block_voxels):
        b1 = min(n_vox, b0 + block_voxels)
        xb, zb = x_pix[b0:b1], z_pix[b0:b1]
        ap_ok, sign = receive_aperture(xb, zb, acq)
        ap_ok, sign = xp.asarray(ap_ok), xp.asarray(sign)
        d_rx = xp.asarray((np.hypot(xb[:, None] - xe[None, :], zb[:, None]) / acq.c0).astype(np.float32))
        tables = []
        for k, ang in enumerate(angles_rad):
            if zea_tx:   # zea: first arrival over the firing elements, minus initial time, plus t_peak
                act = np.flatnonzero(apod[k])
                tx = (d_rx[:, xp.asarray(act)] + xp.asarray(t0[k, act])[None, :]).min(axis=1)
                tx = tx + np.float32(acq.t_peak - t_init[k])
            else:
                tx = xp.asarray(plane_tx_delay(xb, zb, ang, acq))
            tau = tx[:, None] + d_rx
            idx = (tau - acq.rx_start_s) * fs_eff
            idx_f = xp.floor(idx)
            frac = (idx - idx_f).astype(xp.float32)
            mask = (ap_ok & (idx >= 0) & (idx <= n_s - 2)).astype(xp.float32)
            idx_i = xp.clip(idx_f, 0, n_s - 2).astype(xp.int32)
            phase = xp.exp(1j * wc * tau).astype(xp.complex64) * mask
            tables.append((idx_i, frac, phase))
        U = xp.zeros((b1 - b0, n_t), dtype=xp.complex64)
        Za = xp.zeros_like(U)
        Zr = xp.zeros_like(U)
        B0 = xp.zeros_like(U)
        for t in range(n_t):
            iq = prep(rf[:, :, :, t])
            for k in range(n_a):
                idx_i, frac, phase = tables[k]
                s = iq[:, :, k]
                interp = s[idx_i, col] * (1.0 - frac) + s[idx_i + 1, col] * frac
                base = interp * phase
                bk = base.sum(axis=1)
                U[:, t] += bk
                Za[:, t] += float(w_ang[k]) * bk
                if w_ang[k] == 0:
                    B0[:, t] += bk
                Zr[:, t] += (base * sign).sum(axis=1)
        for key, arr in (("U", U), ("Z_ang", Za), ("Z_rx", Zr), ("B0", B0)):
            out[key][b0:b1] = arr.get() if hasattr(arr, "get") else arr
        if verbose:
            print(f"  voxels {b1}/{n_vox}  ({time.perf_counter() - t_start:.1f} s)", flush=True)
    return out
