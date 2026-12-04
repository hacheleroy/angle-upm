"""End-to-end CPU test: synthetic RF -> beamforming -> SVD -> UPM gate widths.

A single target moving axially at 8 mm/s (1000 Hz) must produce Angle-UPM and
receive-UPM gates centred on it, with widths close to 2c tan(dphi/2)/(k0 sigma).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.analysis import peak_widths_db, to_db  # noqa: E402
from angle_upm.beamform import Acquisition, beamform_fields  # noqa: E402
from angle_upm.core import svd_temporal_projector, upm_phase_sums  # noqa: E402
from angle_upm.synthetic import make_rf  # noqa: E402


def test_single_target_gate():
    acq = Acquisition()
    fr, v = 1000.0, 8e-3
    rf, _ = make_rf(acq, 16, fr, [dict(x0=0.0, z0=10.95e-3, vx=0.0, vz=v, amp=1.0)],
                    n_tissue=40, noise=0.005, fov_x=(-1.5e-3, 1.5e-3), fov_z=(10e-3, 12e-3))
    x = np.arange(-0.3e-3, 0.3e-3 + 1e-12, 1e-6)
    z = np.array([11.0e-3])
    f = beamform_fields(rf, x, z, acq, verbose=False)
    zp = np.linspace(10e-3, 12e-3, 21)
    fp = beamform_fields(rf, np.linspace(-1.5e-3, 1.5e-3, 31), zp, acq, verbose=False)
    P = svd_temporal_projector(fp["U"], 1, 16)
    k0 = 2 * np.pi * acq.fc / acq.c0
    dphi = 2 * k0 * v / fr
    c = 0.1
    for key, sigma in (("Z_ang", np.mean(np.abs(np.sin(np.deg2rad(acq.angles_deg))))), ("Z_rx", None)):
        out = upm_phase_sums(f["U"] @ P, f[key] @ P, c)["UPM"]
        peaks = peak_widths_db(x * 1e3, to_db(out), min_height_db=-10.0)
        assert peaks, key
        best = max(peaks, key=lambda p: p.level_db)
        assert abs(best.x_mm) < 0.01, (key, best)
        assert np.sign(out[np.argmax(np.abs(out))]) > 0  # moving away -> dphi < 0 -> P_UPM > 0
        if sigma is not None:
            w_pred = 2 * c * np.tan(dphi / 2) / (k0 * sigma) * 1e3
            assert abs(best.width_mm - w_pred) / w_pred < 0.25, (best.width_mm, w_pred)
