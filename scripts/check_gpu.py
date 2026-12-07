#!/usr/bin/env python3
"""Check that CuPy (required) and mach (optional) work on this GPU.

  python scripts/check_gpu.py

Prints one [ok]/[FAIL]/[warn] line per check and exits with 1 if a required
check fails. The Angle-UPM pipeline needs CuPy only (its own DAS kernel);
mach is checked because the Angle-NSI code used it for plane-wave delays.
"""
from __future__ import annotations

import sys
import time

import numpy as np


def point_target_rf(n_el=128, pitch=0.1e-3, fs=62.5e6, fc=15.625e6, c=1481.0,
                    x0=0.0, z0=10e-3, n_s=2048, n_frames=2):
    """0-degree plane wave, one point scatterer: RF of shape (n_el, n_s, n_frames)."""
    xe = (np.arange(n_el) - (n_el - 1) / 2) * pitch
    t = np.arange(n_s) / fs
    tau = (z0 + np.hypot(xe - x0, z0)) / c
    dt = t[None, :] - tau[:, None]
    rf = np.cos(2 * np.pi * fc * dt) * np.exp(-(dt * fc / 1.5) ** 2)
    rf = np.repeat(rf[:, :, None], n_frames, axis=2).astype(np.float32)
    return rf, xe


def main() -> int:
    required_ok = True
    try:
        import cupy as cp
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] import cupy: {type(e).__name__}: {e}")
        return 1

    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    _, total = cp.cuda.runtime.memGetInfo()
    rt = cp.cuda.runtime.runtimeGetVersion()
    print(f"[ok]   CuPy {cp.__version__}, CUDA runtime {rt // 1000}.{rt % 1000 // 10}, "
          f"{name} (sm_{props['major']}{props['minor']}), {total / 2**30:.1f} GB")

    def check(label, fn, required=True):
        nonlocal required_ok
        try:
            t0 = time.perf_counter()
            msg = fn()
            cp.cuda.Device().synchronize()
            print(f"[ok]   {label}: {msg} ({(time.perf_counter() - t0) * 1e3:.0f} ms)")
        except Exception as e:  # noqa: BLE001
            tag = "FAIL" if required else "warn"
            required_ok &= not required
            print(f"[{tag}] {label}: {type(e).__name__}: {e}")

    rng = np.random.default_rng(0)

    def kernels():  # elementwise + reduction -> compiled at run time with NVRTC
        a = cp.arange(1_000_000, dtype=cp.float32) / 1e6
        got, ref = float((a * a).sum()), float(np.sum((np.arange(1_000_000) / 1e6) ** 2))
        assert abs(got - ref) / ref < 1e-4, (got, ref)
        return "elementwise + reduction match NumPy"

    def fft():  # cuFFT, used by the Hilbert demodulator
        x = (rng.standard_normal((2048, 128)) + 1j * rng.standard_normal((2048, 128))).astype(np.complex64)
        err = float(np.abs(cp.fft.fft(cp.asarray(x), axis=0).get() - np.fft.fft(x, axis=0)).max())
        assert err < 1e-2, err
        return f"max |error| vs NumPy {err:.1e}"

    def svd():  # cuSOLVER, used by the SVD clutter filter
        m = (rng.standard_normal((4000, 400)) + 1j * rng.standard_normal((4000, 400))).astype(np.complex64)
        M = cp.asarray(m)
        u, s, vh = cp.linalg.svd(M, full_matrices=False)
        rel = float(cp.linalg.norm((u * s) @ vh - M) / cp.linalg.norm(M))
        assert rel < 1e-4, rel
        return f"4000x400 complex, reconstruction error {rel:.1e}"

    def mach_point():
        import mach
        fs, c = 62.5e6, 1481.0
        rf, xe = point_target_rf(fs=fs, c=c)
        xg = np.arange(-1e-3, 1e-3 + 1e-9, 10e-6)
        zg = np.arange(9e-3, 11e-3 + 1e-9, 10e-6)
        X, Z = np.meshgrid(xg, zg, indexing="ij")
        scan = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], axis=1).astype(np.float32)
        rx = np.stack([xe, np.zeros_like(xe), np.zeros_like(xe)], axis=1).astype(np.float32)
        tx = (scan[:, 2] / c).astype(np.float32)
        out = mach.beamform(cp.asarray(rf), cp.asarray(rx), cp.asarray(scan), cp.asarray(tx),
                            rx_start_s=0.0, sampling_freq_hz=fs, f_number=1.0, sound_speed_m_s=c)
        img = cp.abs(cp.asarray(out)[:, 0]).get().reshape(X.shape)
        i, j = np.unravel_index(np.argmax(img), img.shape)
        dx, dz = X[i, j] * 1e6, (Z[i, j] - 10e-3) * 1e6
        assert abs(dx) <= 30 and abs(dz) <= 30, (dx, dz)
        return f"mach {getattr(mach, '__version__', '?')}, point target found at ({dx:+.0f}, {dz:+.0f}) um"

    check("CUDA kernels", kernels)
    check("FFT", fft)
    check("SVD", svd)
    check("mach beamformer (optional, first call compiles for this GPU)", mach_point, required=False)

    print("GPU ready for the Angle-UPM pipeline." if required_ok else "A required check failed.")
    return 0 if required_ok else 1


if __name__ == "__main__":
    sys.exit(main())
