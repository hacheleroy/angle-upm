#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
py="$HOME/venvs/angle-upm/bin/python"
if [[ ! -x "$py" ]]; then py="$(command -v python)"; fi
start=54108
block=324
frames=$((4 * block))
rf="$HOME/data/open-h-rf/mouse45_s${start}_n${frames}.h5"
root=results/ulm45_replication
mkdir -p "$root" "$(dirname "$rf")"
exec > >(tee "$root/batch.log") 2>&1

if [[ ! -s "$rf" ]]; then
  "$py" -u scripts/fetch_open_h_rf.py fetch \
    ulmshare/data/mouse_45_acquisition_1_zea.hdf5 \
    --start "$start" --frames "$frames" --out "${rf%.h5}.partial.h5"
  mv "${rf%.h5}.partial.h5" "$rf"
fi

run() {
  local name="$1"
  shift
  local out="$root/$name"
  mkdir -p "$out"
  if [[ -f "$out/fig_calibration.png" && -f "$out/summary.json" && -f "$out/arrays.npz" ]]; then
    return
  fi
  "$py" -u scripts/run_mbtrace.py --rf "$rf" --block-frames "$block" \
    --svd-low 8 --out "$out" "$@" 2>&1 | tee "$out/run.log"
}

run quick --max-frames "$block"
run reference --max-frames "$frames"
read -r iq depth < <("$py" - "$root/reference/summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    summary = json.load(f)
print("yes" if summary["data"]["iq_conjugated"] else "no",
      summary["cross_section_depth_mm"])
PY
)

for angle in 3.7 7.3 11; do
  run "pair_$angle" --max-frames "$frames" --iq-conj "$iq" \
    --cross-depth-mm "$depth" --angles "0,$angle"
done

"$py" - "$root" <<'PY'
import csv
import json
import sys
from pathlib import Path

import numpy as np
from angle_upm.analysis import detection_metrics, to_db

root = Path(sys.argv[1])
rows = []
with np.load(root / "reference" / "arrays.npz") as ref:
    db = to_db(np.sqrt(ref["map_pd"]))
    phase = ref["map_phase"]
    n_flow = int(np.count_nonzero(db > -20))
    n_bg = int(np.count_nonzero(db < -35))
    print(f"Fixed reference: {n_flow} flow pixels, {n_bg} background pixels, "
          f"PD minimum {db.min():.2f} dB")
    for angle in ("3.7", "7.3", "11"):
        folder = root / f"pair_{angle}"
        summary = json.loads((folder / "summary.json").read_text())
        with np.load(folder / "arrays.npz") as data:
            for key in ("map_x_mm", "map_z_mm"):
                np.testing.assert_array_equal(data[key], ref[key])
            for pair in summary["matched_pairs"]:
                c, ca = pair["receive_c"], pair["angle_c"]
                row = dict(angle_deg=angle, receive_c=c, angle_c=ca,
                           flow_pixels=n_flow, background_pixels=n_bg)
                for domain, value in (("rx", c), ("ang", ca), ("angcal", ca)):
                    scores = detection_metrics(data[f"map_upm_{domain}_{value:g}"], db, phase)
                    for metric in ("auc", "signed_cnr"):
                        row[f"{domain}_{metric}"] = scores[metric]
                rows.append(row)
out = root / "fixed_mask_scores.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} matched-gate comparisons to {out}")
PY
