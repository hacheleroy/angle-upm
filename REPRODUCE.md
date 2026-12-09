# Angle-UPM reproducibility materials

This repository accompanies the manuscript. The original data providers distribute the raw channel recordings. The repository contains the analysis code and numerical reference outputs.

## Rebuild all manuscript figures on CPU

From a clean checkout, use Python 3.12 and run:

```bash
python -m pip install -r requirements-figures.txt
python paper/reproduce_figures.py
```

The output directory is `results/paper_figures`; use `--out /another/directory` to change it. All nine PDF/PNG figure pairs are generated without LaTeX, a GPU, raw channel recordings or a separate download. The model is recalculated for Figures 2-4. The empirical figures are redrawn from the compact derived inputs in `reference_results/presentation/presentation_inputs.npz`. Those inputs are the output of beamforming and temporal filtering, not raw data. Rebuilding the figures and repeating the full RF/IQ reconstruction are separate stages.

| Figure | Output stem | Source and validation |
| --- | --- | --- |
| 1 | `fig01_listing` | `paper/upm_listing.py`; the listing is executed on deterministic complex fields and checked against `upm_phase_sums`. |
| 2 | `fig02_gate` | Recomputed point-target quadrature angles and gate supports from `paper/make_fig_data.py`. |
| 3 | `fig03_width` | Recomputed predicted and simulated widths; the six theory tables must agree numerically with `paper/data`. |
| 4 | `fig04_robustness` | Recomputed phase error, lateral motion and pair imbalance data. |
| 5 | `fig_synthetic_direction` | Saved synthetic maps and three-row profiles; common UPM color limits and positive flow toward the probe. |
| 6 | `fig_mbtrace_matched` | Saved MBTrace maps and profiles; the plotted profiles are checked against `reference_results/mbtrace-matched-profile.dat`. |
| 7 | `fig_steering_span_paper` | Absolute scores from `fixed_mask_scores.csv`; calculated gap changes must agree with `paired_gap_changes.csv`. |
| 8 | `fig_ulm43_matched_maps` | Original mouse 43 window beginning at frame 60,000. Panel (a) uses the same three transmits as UPM (-11, 0, +11 degrees), with Kasai velocity `c0 * frame_rate * phase / (4*pi*fc)` and the three-transmit PD > -25 dB display mask. UPM maps are unmasked. Scoring retains the fixed nine-angle PD masks and phase reference; map CNR/AUC must agree with the saved table. |
| 9 | `fig_noise_matched_width` | `reference_results/angle_upm_noise/noise_sweep.csv`, with simulation settings in the adjacent JSON file. The nominal noiseless width is fixed. |

`figure_manifest.json` records every figure hash, package versions, input-table hashes, the compact input hash and numerical checks. PDF creation timestamps are suppressed. The five map/statistical figures are drawn by `scripts/prepare_submission_figures.py`; the build script also regenerates the theory panels and listing. The reference manifest records the files used for the manuscript. Font/rendering differences between platforms may affect file hashes; the numerical comparisons are checked independently of image hashes.

To rebuild the compact map input after the full saved runs are available, run:

```bash
python scripts/prepare_submission_figures.py \
  --results results \
  --scores results/ulm_window_replication/fixed_mask_scores.csv \
  --gaps results/ulm_window_replication/paired_gap_changes.csv \
  --noise results/angle_upm_noise/noise_sweep.csv \
  --mbtrace-profile reference_results/mbtrace-matched-profile.dat \
  --out results/presentation
```

This reads `synthetic_gpu`, `mbtrace_cal`, `ulm43_1200` and `ulm43_pair_11_iqplain` below the results directory. The exact input-field names, frame selections, units, display signs and mask conventions are given in the plotting source and output manifest. Below are the commands for full reconstruction.

## Setup

Use Python 3.12 from the repository root. Install with:

    python -m pip install -r requirements.txt
    python -m pip install -r requirements-gpu.txt huggingface_hub hdf5plugin
    python -m pip install --no-deps -e .
    python -m pytest -q

The reported GPU runs used CuPy 14.2.0 and mach-beamform 0.1.3. The noise sweep and steering plot can run on CPU.

- MBTrace: https://uofi.box.com/s/8w3igtnilb7uilr2jxh07jln6j6f3opx (Open-NSI ExampleData/MBTrace.mat).
- ULMShare: https://doi.org/10.20383/103.01550. We used the zea conversion at https://huggingface.co/datasets/nvidia/Open-H-RF, acquisition 1 for mice 10, 43 and 45.

## Run commands

    MBTRACE="$HOME/data/Open-NSI/Basic/data/MBTrace.mat"
    python scripts/make_synthetic.py --out results/synthetic/rf.npy
    python scripts/run_mbtrace.py --rf results/synthetic/rf.npy --preset synthetic --out results/synthetic_gpu
    python scripts/run_mbtrace.py --rf "$MBTRACE" --out results/mbtrace_cal
    python scripts/validate_mach_angle_upm.py --preset synthetic --rf results/synthetic/rf.npy --out results/mach_synthetic
    python scripts/validate_mach_angle_upm.py --preset mbtrace --rf "$MBTRACE" --max-frames 100 --wrap-diagnostic --out results/mach_mbtrace_wrap_products
    python scripts/run_angle_upm_noise.py --trials 8192 --seed 20261208 --out results/angle_upm_noise

    mkdir -p "$HOME/data/open-h-rf"
    for mouse in 43 10; do
      rf="$HOME/data/open-h-rf/mouse${mouse}_s60000_n1200.h5"
      python scripts/fetch_open_h_rf.py fetch "ulmshare/data/mouse_${mouse}_acquisition_1_zea.hdf5" \
        --start 60000 --frames 1200 --out "$rf"
      python scripts/run_mbtrace.py --rf "$rf" --max-frames 1200 --block-frames 300 --svd-low 8 \
        --out "results/ulm${mouse}_1200"
    done

    rf="$HOME/data/open-h-rf/mouse43_s60000_n1200.h5"
    for angle in 2.8 5.5 8.2 11; do
      suffix=""
      if [[ "$angle" == 8.2 || "$angle" == 11 ]]; then suffix="_iqplain"; fi
      python scripts/run_mbtrace.py --rf "$rf" --max-frames 1200 --block-frames 300 \
        --svd-low 8 --cross-depth-mm 9.5 --angles "0,$angle" --iq-conj no \
        --out "results/ulm43_pair_$angle$suffix"
    done
    bash scripts/mouse45_replication.sh
    python scripts/run_ulm_window_replication.py
    python scripts/score_background_sensitivity.py
    python scripts/plot_steering_span_paper.py \
      --csv results/ulm_window_replication/paired_gap_changes.csv \
      --out results/ulm_window_replication/fig_steering_span_paper

## Reference outputs

| Manuscript result | Command or reference output |
| --- | --- |
| Point-target width and robustness (figures 2–4) | `python paper/make_fig_data.py`; tables in `paper/data/` |
| Synthetic flow direction (figure 5) | Synthetic GPU run above; `reference_results/synthetic_gpu/summary.json` |
| Matched-width MBTrace comparison (figure 6) | MBTrace run above; `reference_results/mbtrace_cal/summary.json` and `reference_results/mbtrace-matched-profile.dat` |
| ULMShare steering-span comparison (figure 7) | Window replication and plotting commands above; `reference_results/ulm_window_replication/paired_gap_changes.csv` |
| Background threshold sensitivity | `scripts/score_background_sensitivity.py`; `reference_results/ulm_background_sensitivity.csv` |
| Beamformer and wrap diagnostics | `scripts/validate_mach_angle_upm.py`; `reference_results/mach_mbtrace_wrap_products/` |
| Matched-width noise sweep | `scripts/run_angle_upm_noise.py`; `reference_results/angle_upm_noise/noise_sweep.csv` |

The reference outputs include numerical summaries, score tables, compact derived map inputs and the MBTrace profile data used in the manuscript. The current figure set is built with `python paper/reproduce_figures.py`; the per-run `fig_maps.png` files are diagnostic displays. The MBTrace profile averages three saved rows and uses every third lateral sample. It displays the negative stored UPM phase sum divided by the product of 2π and the number of frame pairs. Empty CSV cells indicate undefined scores.
