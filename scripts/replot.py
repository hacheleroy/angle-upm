#!/usr/bin/env python3
"""Redraw the figures of a finished run_mbtrace.py run from its arrays.npz and summary.json.

No beamforming and no GPU: useful after a change to the figures only.

  python scripts/replot.py results/mbtrace_cal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mbtrace import make_figures  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="results folder written by run_mbtrace.py")
    p.add_argument("--c-display", type=float, default=None, help="default: value used for the run (0.1)")
    a = p.parse_args()
    summary = json.loads((a.out / "summary.json").read_text())
    d = np.load(a.out / "arrays.npz")
    grids, results = {}, {}
    for g in ("paper", "map", "profile"):
        if f"{g}_x_mm" not in d.files:
            continue
        grids[g] = (d[f"{g}_x_mm"] * 1e-3, d[f"{g}_z_mm"] * 1e-3)
        skip = {f"{g}_x_mm", f"{g}_z_mm"}
        results[g] = {k[len(g) + 1:]: d[k].astype(float).reshape(-1) for k in d.files
                      if k.startswith(g + "_") and k not in skip and not k.startswith("paper_null_shift_")}
    null_shift = {k.split("_")[3]: d[k].astype(float) for k in d.files if k.startswith("paper_null_shift_")}
    args = SimpleNamespace(out=a.out, frame_rate=summary.get("frame_rate_hz", 1000.0),
                           c_display=a.c_display if a.c_display is not None else summary.get("c_display", 0.1))
    make_figures(args, grids, results, summary, summary["c_values_receive"], summary["angle_c_per_receive_c"],
                 int(d["n_pairs"]), null_shift=null_shift or None)
    print(f"Figures redrawn in {a.out}")


if __name__ == "__main__":
    main()
