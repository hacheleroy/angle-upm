"""Metrics used on experimental data: lever arms, detection metrics, vessel widths."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.analysis import Peak, auc, detection_metrics, vessel_widths  # noqa: E402
from angle_upm.beamform import Acquisition, lever_arms  # noqa: E402


def test_lever_arms_mbtrace():
    s_th, s_rx = lever_arms(Acquisition(), 10e-3)
    assert abs(s_th - 2 * np.sin(np.deg2rad([1, 2, 3, 4])).sum() / 9) < 1e-6   # +-4 deg, 9 angles
    assert abs(s_rx - (np.sqrt(1.25) - 1) / 0.5) < 2e-3          # F#1 half-aperture split


def test_auc_and_detection():
    assert auc([2, 3], [0, 1]) == 1.0 and auc([1], [1]) == 0.5
    rng = np.random.default_rng(0)
    pd_db = np.r_[np.zeros(100), np.full(1000, -50.0)]
    phase = np.r_[np.full(100, -0.5), rng.uniform(-np.pi, np.pi, 1000)]
    m = np.r_[np.full(100, 5.0), rng.normal(0, 1, 1000)]          # flow gated with sign -sign(phase)
    d = detection_metrics(m, pd_db, phase)
    assert d["signed_cnr"] > 4 and d["auc"] > 0.95 and d["flow_bg_ratio"] > 4


def test_vessel_widths_fwhm_and_sign():
    x = np.linspace(-1, 1, 4001)
    rng = np.random.default_rng(1)
    prof = np.exp(-0.5 * (x / 0.02) ** 2) - np.exp(-0.5 * ((x - 0.6) / 0.03) ** 2) \
        + 0.02 * rng.standard_normal(x.size)
    rows = vessel_widths(x, prof, [Peak(0.0, 0.0, 0.2), Peak(0.6, -3.0, 0.2), Peak(-0.6, -6.0, 0.2)],
                         signs=[1, -1, 1])
    assert rows[0]["resolved"] and abs(rows[0]["width_mm"] - 2.3548 * 0.02) < 0.005
    assert rows[1]["resolved"] and abs(rows[1]["width_mm"] - 2.3548 * 0.03) < 0.007
    assert not rows[2]["resolved"]
