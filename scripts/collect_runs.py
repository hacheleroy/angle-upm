#!/usr/bin/env python3
"""Compare several run_mbtrace.py runs (e.g. angle subsets or datasets) in one table and figure.

  python scripts/collect_runs.py results/ulm43_a* results/mbtrace_cal --out results/angle_sweep

For each run: angles, sigma_theta / sigma_rx, and at matched gate width
(angle c = receive c x sigma_theta / sigma_rx) the signed CNR, ROC area and
number of resolved vessels of receive UPM, Angle-UPM and calibrated Angle-UPM.
Writes <out>.csv and <out>.png.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(run: Path):
    s = json.loads((run / "summary.json").read_text())
    ang = s.get("angles_deg_firing_order")
    row = {"run": run.name, "source": str(s.get("data", {}).get("source", ""))[-45:],
           "n_tx": len(ang) if ang else None, "max_angle_deg": max(abs(a) for a in ang) if ang else None,
           "sigma_theta": s["sigma_theta"], "sigma_rx": s["sigma_rx"],
           "ratio": s["sigma_theta"] / s["sigma_rx"], "frames": s["frames_used"],
           "blocks": len(s.get("frame_blocks", [[0]]))}
    for p in s.get("matched_pairs", []):
        c = p["receive_c"]
        for lab, short in (("receive", "rx"), ("angle", "ang"), ("angle, calibrated", "angcal")):
            if lab in p:
                for k in ("signed_cnr", "auc", "vessels_resolved", "direction_agreement_with_cfi"):
                    row[f"{short}_{k}@{c:g}"] = p[lab].get(k)
    off = s.get("track_offsets", {}).get("median_abs_offset_um", {})
    for k, v in off.items():
        row[f"offset_um_{k}"] = v
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/collected"))
    p.add_argument("--c", type=float, default=0.32, help="receive c of the matched pair shown in the figure")
    a = p.parse_args()
    rows = [load(r) for r in a.runs if (r / "summary.json").is_file()]
    rows.sort(key=lambda r: r["ratio"])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    c = a.c
    print(f"Matched gate width at receive c = {c:g} (angle c = {c:g} x sigma_theta/sigma_rx):")
    print(f"{'run':<22}{'n_tx':>5}{'max deg':>8}{'s_th/s_rx':>10} | {'CNR rx':>7}{'ang':>7}{'cal':>7} | "
          f"{'AUC rx':>7}{'ang':>7}{'cal':>7} | {'res rx':>6}{'ang':>5}{'cal':>5}")

    def f(v, n=2):
        return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
    for r in rows:
        print(f"{r['run']:<22}{r['n_tx']:>5}{r['max_angle_deg']:>8.1f}{r['ratio']:>10.3f} | "
              + "".join(f"{f(r.get(f'{d}_signed_cnr@{c:g}')):>7}" for d in ("rx", "ang", "angcal")) + " | "
              + "".join(f"{f(r.get(f'{d}_auc@{c:g}'), 3):>7}" for d in ("rx", "ang", "angcal")) + " | "
              + "".join(f"{f(r.get(f'{d}_vessels_resolved@{c:g}'), 0):>6}" for d in ("rx", "ang", "angcal")))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    x = np.array([r["ratio"] for r in rows])
    for d, col, lab in (("ang", "#E3A08F", "Angle-UPM"), ("angcal", "#8B1A1A", "Angle-UPM calibrated")):
        for a_, k, ylab in ((ax[0], "signed_cnr", "signed CNR, angle / receive"),
                            (ax[1], "auc", "AUC - 0.5, angle / receive")):
            ys = []
            for r in rows:
                va, vr = r.get(f"{d}_{k}@{c:g}"), r.get(f"rx_{k}@{c:g}")
                if va is None or vr is None:
                    ys.append(np.nan)
                elif k == "auc":
                    ys.append((va - 0.5) / (vr - 0.5) if vr != 0.5 else np.nan)
                else:
                    ys.append(va / vr if vr else np.nan)
            a_.plot(x, ys, "o-", color=col, label=lab)
            a_.set_ylabel(ylab)
    for a_ in ax:
        a_.axhline(1, color="k", lw=0.8, ls="--")
        a_.set_xlabel("sigma_theta / sigma_rx (angular lever arm relative to receive)")
        a_.legend(fontsize=8)
    for r, xi in zip(rows, x):
        ax[0].annotate(r["run"], (xi, 0), textcoords="offset points", xytext=(0, 4), fontsize=6, rotation=90,
                       xycoords=("data", "axes fraction"))
    fig.suptitle(f"Matched gate width (receive c = {c:g})")
    fig.savefig(a.out.with_suffix(".png"), dpi=150)
    print(f"Wrote {a.out.with_suffix('.csv')} and {a.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
