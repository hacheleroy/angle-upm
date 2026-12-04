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
    a = p.parse_args()
    targets = [
        dict(x0=-0.80e-3, z0=10.85e-3, vx=0.0, vz=+8e-3, amp=1.0),
        dict(x0=+0.40e-3, z0=11.15e-3, vx=0.0, vz=-6e-3, amp=1.0),
        dict(x0=+1.20e-3, z0=10.90e-3, vx=0.0, vz=+6e-3, amp=1.0),
        dict(x0=+1.32e-3, z0=10.90e-3, vx=0.0, vz=+6e-3, amp=1.0),
    ]
    rf, traj = make_rf(Acquisition(), a.frames, a.frame_rate, targets, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, rf)
    with open(a.out.with_suffix(".json"), "w") as f:
        json.dump({"targets": targets, "frame_rate_hz": a.frame_rate, "frames": a.frames,
                   "shape": list(rf.shape)}, f, indent=2)
    print(f"wrote {a.out} {rf.shape}")


if __name__ == "__main__":
    main()
