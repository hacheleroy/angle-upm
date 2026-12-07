"""Left/right phase balance: exact on fields, and re-centres a shifted angular null."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.analysis import peak_widths_db, to_db  # noqa: E402
from angle_upm.beamform import Acquisition, beamform_fields  # noqa: E402
from angle_upm.core import (lr_correlation, lr_fields, phase_balance,  # noqa: E402
                            svd_temporal_projector, upm_phase_sums)
from angle_upm.synthetic import make_rf  # noqa: E402


def test_phase_balance_exact():
    rng = np.random.default_rng(0)
    shape = (50, 30)
    b = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    b0 = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    delta = rng.uniform(-2, 2, shape[0])
    BL, BR = b * np.exp(-0.5j * delta)[:, None], b * np.exp(0.5j * delta)[:, None]
    U, Z = BL + BR + b0, BR - BL
    L, R = lr_fields(U, Z, b0)
    assert np.allclose(L, BL) and np.allclose(R, BR)
    assert np.allclose(np.angle(lr_correlation(U, Z, b0)), delta)
    U2, Z2 = phase_balance(U, Z, b0, lr_correlation(U, Z, b0))
    assert np.allclose(Z2, 0, atol=1e-12) and np.allclose(U2, 2 * b + b0)


def test_calibration_recentres_angle_null():
    acq = Acquisition()
    fr, v, eps = 1000.0, 8e-3, 2e-9
    err = eps * np.sign(acq.angles_deg)                    # antisymmetric transmit error
    rf, _ = make_rf(acq, 16, fr, [dict(x0=0.0, z0=10.95e-3, vx=0.0, vz=v, amp=1.0)],
                    n_tissue=40, noise=0.005, fov_x=(-1.5e-3, 1.5e-3), fov_z=(10e-3, 12e-3),
                    tx_delay_error_s=err)
    fp = beamform_fields(rf, np.linspace(-1.5e-3, 1.5e-3, 31), np.linspace(10e-3, 12e-3, 21), acq,
                         verbose=False)
    P = svd_temporal_projector(fp["U"], 1, 16)
    # window-averaged right/left correlation over the target's point-spread function
    R = lr_correlation(fp["U"] @ P, fp["Z_ang"] @ P, fp["B0"] @ P).sum()
    k0 = 2 * np.pi * acq.fc / acq.c0
    assert abs(np.angle(R) + 2 * k0 * acq.c0 * eps) < 0.05   # later right-group arrival = negative phase
    x = np.arange(-0.2e-3, 0.2e-3 + 1e-12, 1e-6)
    f = beamform_fields(rf, x, np.array([11.0e-3]), acq, verbose=False)
    U, Z, B0 = f["U"] @ P, f["Z_ang"] @ P, f["B0"] @ P

    def centre(u, z):
        out = upm_phase_sums(u, z, 0.1)["UPM"]
        return max(peak_widths_db(x * 1e3, to_db(out), min_height_db=-10.0), key=lambda p: p.level_db).x_mm

    raw = centre(U, Z)
    U2, Z2 = phase_balance(U, Z, B0, np.full(x.size, R))
    cal = centre(U2, Z2)
    assert abs(raw) > 0.04, raw            # the error moves the angular null by tens of um
    assert abs(cal) < 0.25 * abs(raw), (raw, cal)   # calibration brings it most of the way back
    # (not all: a delay error also misaligns envelopes, which a phase correction cannot undo)
