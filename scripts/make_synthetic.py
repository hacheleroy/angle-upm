#!/usr/bin/env python3
"""Write a small synthetic MBTrace-like RF file (samples, 128, 9, frames) for testing.

Targets (frame rate 1000 Hz):
  A  x = -0.80 mm, moving down  (+z) at 8 mm/s
  B  x = +0.40 mm, moving up    (-z) at 6 mm/s
  C  x = +1.20 / +1.32 mm (120 um apart), both moving down at 6 mm/s
Static tissue scatterers provide clutter removed by the SVD filter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.beamform import Acquisition  # noqa: E402
from angle_upm.synthetic import make_rf  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/synthetic/rf.npy"))
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--frame-rate", type=float, default=1000.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tx-error-ns", type=float, default=0.0,
                   help="antisymmetric transmit delay error: +e for positive, -e for negative angles")
    a = p.parse_args()
    targets = [
        dict(x0=-0.80e-3, z0=10.85e-3, vx=0.0, vz=+8e-3, amp=1.0),
        dict(x0=+0.40e-3, z0=11.15e-3, vx=0.0, vz=-6e-3, amp=1.0),
        dict(x0=+1.20e-3, z0=10.90e-3, vx=0.0, vz=+6e-3, amp=1.0),
        dict(x0=+1.32e-3, z0=10.90e-3, vx=0.0, vz=+6e-3, amp=1.0),
    ]
    acq = Acquisition()
    err = a.tx_error_ns * 1e-9 * np.sign(acq.angles_deg)
    rf, traj = make_rf(acq, a.frames, a.frame_rate, targets, seed=a.seed, tx_delay_error_s=err)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, rf)
    with open(a.out.with_suffix(".json"), "w") as f:
        json.dump({"targets": targets, "frame_rate_hz": a.frame_rate, "frames": a.frames,
                   "tx_error_ns": a.tx_error_ns,
                   "shape": list(rf.shape)}, f, indent=2)
    print(f"wrote {a.out} {rf.shape}")


if __name__ == "__main__":
    main()
