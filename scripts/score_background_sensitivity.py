"""Score the narrowest and widest pairs against one mask per window."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import numpy as np
from angle_upm.analysis import detection_metrics, to_db
from run_ulm_window_replication import CONFIG, ROOT, original_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "background_sensitivity.csv")
    args = parser.parse_args()
    rows = []
    for mouse, (_, initial, starts, angles) in CONFIG.items():
        for start in sorted((initial, *starts)):
            if start == initial:
                reference, pairs = original_runs(mouse, angles)
            else:
                folder = ROOT / f"mouse{mouse}_s{start}"
                reference = folder / "reference"
                pairs = {angle: folder / f"pair_{angle}" for angle in angles}
            with ExitStack() as stack:
                ref = stack.enter_context(np.load(reference / "arrays.npz"))
                db = to_db(np.sqrt(ref["map_pd"]))
                trials = []
                for angle in (angles[0], angles[-1]):
                    dest = pairs[angle]
                    summary = json.loads((dest / "summary.json").read_text())
                    match = next(p for p in summary["matched_pairs"] if p["receive_c"] == .32)
                    arrays = stack.enter_context(np.load(dest / "arrays.npz"))
                    for key in ("map_x_mm", "map_z_mm"):
                        np.testing.assert_array_equal(arrays[key], ref[key])
                    trials.append((match["angle_c"], arrays))
                for threshold in (-30, -32.5, -35, -37.5, -40):
                    row = dict(mouse=mouse, start_frame=start, background_db=threshold,
                               flow_pixels=int((db > -20).sum()),
                               background_pixels=int((db < threshold).sum()))
                    scores = [{
                        name: detection_metrics(arrays[f"map_upm_{name}_{gate:g}"],
                                                db, ref["map_phase"], background_db=threshold)
                        for name, gate in (("rx", .32), ("ang", c), ("angcal", c))
                    } for c, arrays in trials]
                    for domain, prefix in (("ang", ""), ("angcal", "cal_")):
                        for metric, name in (("signed_cnr", "cnr"), ("auc", "auc")):
                            values = [score[method][metric] for score in scores for method in ("rx", domain)]
                            row[f"{prefix}{name}_gap_reduction"] = (
                                values[0] - values[1] - values[2] + values[3]
                                if all(v is not None for v in values) else None
                            )
                    rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
