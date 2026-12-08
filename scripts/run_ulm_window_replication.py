from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path.cwd()
ROOT = REPO / "results/ulm_window_replication"
DATA = Path.home() / "data/open-h-rf"
CONFIG = {
    43: (300, 60000, (30000, 90000, 120000), ("2.8", "5.5", "8.2", "11")),
    45: (324, 54108, (26892, 81000, 108216), ("3.7", "7.3", "11")),
}
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(REPO / "src"), os.environ.get("PYTHONPATH")])
)
sys.path.insert(0, str(REPO / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from angle_upm.analysis import detection_metrics, to_db


def run_logged(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {log.relative_to(ROOT)}", flush=True)
    with log.open("w") as output:
        with subprocess.Popen(
            [sys.executable, "-u", *map(str, args)], cwd=REPO,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                output.write(line)
                output.flush()
            if process.wait():
                raise RuntimeError(f"Command failed. See {log}")


def acquire(mouse, start, frames, folder):
    rf = DATA / f"mouse{mouse}_s{start}_n{frames}.h5"
    if not rf.is_file():
        DATA.mkdir(parents=True, exist_ok=True)
        partial = rf.with_suffix(".partial.h5")
        run_logged(["scripts/fetch_open_h_rf.py", "fetch",
                    f"ulmshare/data/mouse_{mouse}_acquisition_1_zea.hdf5",
                    "--start", start, "--frames", frames, "--out", partial],
                   folder / "download.log")
        partial.replace(rf)
    return rf


def beamform(rf, block, folder, angle=None):
    marker = folder / ".complete"
    if marker.is_file() and all((folder / f).is_file() for f in ("arrays.npz", "summary.json")):
        return
    args = ["scripts/run_mbtrace.py", "--rf", rf, "--max-frames", 4 * block,
            "--block-frames", block, "--svd-low", 8, "--iq-conj", "no",
            "--grids", "paper,map", "--out", folder]
    if angle is not None:
        args += ["--angles", f"0,{angle}"]
    run_logged(args, folder / "run.log")
    marker.touch()


def original_runs(mouse, angles):
    results = REPO / "results"
    if mouse == 43:
        return results / "ulm43_1200", {
            angle: results / f"ulm43_pair_{angle}{'_iqplain' if angle in ('8.2', '11') else ''}"
            for angle in angles
        }
    folder = results / "ulm45_replication"
    return folder / "reference", {angle: folder / f"pair_{angle}" for angle in angles}


def score_window(mouse, start, block, original, ref_dir, pairs):
    rows = []
    reference_summary = json.loads((ref_dir / "summary.json").read_text())
    with np.load(ref_dir / "arrays.npz") as ref:
        db = to_db(np.sqrt(ref["map_pd"]))
        phase = ref["map_phase"]
        for angle, folder in pairs.items():
            s = json.loads((folder / "summary.json").read_text())
            expected = [[i * block, (i + 1) * block] for i in range(4)]
            if (s["frame_blocks"] != expected or s["svd"][0] != 8
                    or s["data"]["iq_conjugated"]
                    or sorted(s["angles_deg_firing_order"]) != [-float(angle), 0, float(angle)]):
                raise ValueError(f"Unexpected settings in {folder}")
            with np.load(folder / "arrays.npz") as data:
                for k in ("map_x_mm", "map_z_mm"):
                    np.testing.assert_array_equal(data[k], ref[k], err_msg=str(folder))
                for pair in s["matched_pairs"]:
                    c, ac = pair["receive_c"], pair["angle_c"]
                    row = dict(mouse=mouse, start_frame=start, original=original,
                               start_s=start / reference_summary["frame_rate_hz"],
                               angle_deg=float(angle), receive_c=c, angle_c=ac,
                               flow_pixels=int(np.count_nonzero(db > -20)),
                               background_pixels=int(np.count_nonzero(db < -35)))
                    for domain, value in (("rx", c), ("ang", ac), ("angcal", ac)):
                        scores = detection_metrics(data[f"map_upm_{domain}_{value:g}"], db, phase)
                        for metric in ("auc", "signed_cnr"):
                            row[f"{domain}_{metric}"] = scores[metric]
                    rows.append(row)
    return rows


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(rows):
    save_csv(ROOT / "fixed_mask_scores.csv", rows)
    windows = {}
    for row in rows:
        key = (row["mouse"], row["start_frame"], row["receive_c"])
        windows.setdefault(key, []).append(row)
    changes = []
    for (mouse, start, gate), items in sorted(windows.items()):
        if len(items) < 2:
            continue
        narrow, wide = min(items, key=lambda r: r["angle_deg"]), max(items, key=lambda r: r["angle_deg"])
        change = dict(mouse=mouse, start_frame=start, start_s=narrow["start_s"],
                      original=narrow["original"], receive_c=gate,
                      narrow_deg=narrow["angle_deg"], wide_deg=wide["angle_deg"])
        for method in ("ang", "angcal"):
            for metric in ("signed_cnr", "auc"):
                vals = [r[f"{m}_{metric}"] for r in (narrow, wide) for m in ("rx", method)]
                change[f"{method}_{metric}_gap_reduction"] = (
                    (vals[0] - vals[1]) - (vals[2] - vals[3])
                    if all(v is not None for v in vals) else None
                )
        changes.append(change)
    save_csv(ROOT / "paired_gap_changes.csv", changes)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for ax, metric, title in zip(axes, ("signed_cnr", "auc"), ("Signed CNR", "ROC AUC")):
        for idx, mouse in enumerate(CONFIG):
            items = [r for r in changes if r["mouse"] == mouse and r["receive_c"] == 0.32]
            for method, offset, label, color in (
                ("ang", -.12, "Uncalibrated", "#24597D"),
                ("angcal", .12, "Calibrated", "#9B4538"),
            ):
                for j, row in enumerate(items):
                    v = row[f"{method}_{metric}_gap_reduction"]
                    if v is not None:
                        ax.scatter(idx + offset + .018 * (j - (len(items) - 1) / 2), v,
                                   marker="D" if row["original"] else "o", color=color,
                                   label=label if idx == 0 and j == 0 else None)
        ax.axhline(0, color="0.5", linewidth=.8)
        ax.set(xticks=[0, 1], xticklabels=["Mouse 43", "Mouse 45"], title=title,
               ylabel="Receive–angle gap reduction", xlim=(-.4, 1.4))
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Narrowest pair to ±11°, matched receive c = 0.32\nDiamonds show original windows")
    fig.savefig(ROOT / "paired_gap_changes.png", dpi=180)
    plt.close(fig)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for mouse, (block, initial, starts, angles) in CONFIG.items():
        ref, pairs = original_runs(mouse, angles)
        rows.extend(score_window(mouse, initial, block, True, ref, pairs))
    report(rows)
    for mouse, (block, _, starts, angles) in CONFIG.items():
        for start in starts:
            folder = ROOT / f"mouse{mouse}_s{start}"
            rf = acquire(mouse, start, block * 4, folder)
            ref = folder / "reference"
            beamform(rf, block, ref)
            pairs = {angle: folder / f"pair_{angle}" for angle in angles}
            for angle, dest in pairs.items():
                beamform(rf, block, dest, angle)
            rows.extend(score_window(mouse, start, block, False, ref, pairs))
            report(rows)
    print(f"Finished: {ROOT}")


if __name__ == "__main__":
    main()
