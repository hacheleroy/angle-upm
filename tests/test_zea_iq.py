"""The Open-H-RF / zea IQ path reproduces the RF path (single moving target)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.analysis import peak_widths_db, to_db  # noqa: E402
from angle_upm.beamform import Acquisition, beamform_fields  # noqa: E402
from angle_upm.core import svd_temporal_projector, upm_phase_sums  # noqa: E402
from angle_upm.synthetic import make_rf, rf_to_zea_subset  # noqa: E402
from angle_upm.zea_io import is_zea_subset, load_zea_subset  # noqa: E402


def _gates(rf, acq):
    x = np.arange(-0.3e-3, 0.3e-3 + 1e-12, 1e-6)
    f = beamform_fields(rf, x, np.array([11.0e-3]), acq, verbose=False)
    fp = beamform_fields(rf, np.linspace(-1.5e-3, 1.5e-3, 31), np.linspace(10e-3, 12e-3, 21), acq, verbose=False)
    P = svd_temporal_projector(fp["U"], 1, rf.shape[3])
    out = {}
    for key in ("Z_ang", "Z_rx"):
        m = upm_phase_sums(f["U"] @ P, f[key] @ P, 0.1)["UPM"]
        out[key] = max(peak_widths_db(x * 1e3, to_db(m), min_height_db=-10.0), key=lambda p: p.level_db)
    return out


def test_iq_subset_matches_rf(tmp_path):
    acq = Acquisition()
    rf, _ = make_rf(acq, 16, 1000.0, [dict(x0=0.0, z0=10.95e-3, vx=0.0, vz=8e-3, amp=1.0)],
                    n_tissue=40, noise=0.005, fov_x=(-1.5e-3, 1.5e-3), fov_z=(10e-3, 12e-3))
    path = rf_to_zea_subset(rf, acq, tmp_path / "sub.h5")
    assert is_zea_subset(path)
    iq, acq_iq, meta = load_zea_subset(path)
    assert acq_iq.iq and acq_iq.upsample == 4 and meta["q_delay_corrected"]
    ref, got = _gates(rf, acq), _gates(iq, acq_iq)
    for key in ("Z_ang", "Z_rx"):
        assert abs(got[key].x_mm - ref[key].x_mm) < 0.01, (key, got[key], ref[key])
        assert abs(got[key].width_mm - ref[key].width_mm) / ref[key].width_mm < 0.15, (key, got[key], ref[key])
