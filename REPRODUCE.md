# Angle-UPM reproducibility materials

This repository accompanies the manuscript. The original data providers distribute the raw channel recordings. The repository contains the analysis code and numerical reference outputs.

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

The reference outputs include numerical summaries, score tables, and the MBTrace profile data used in the manuscript. For the compact MBTrace and synthetic maps, use the matched-gate row of each run's `fig_maps.png`. The MBTrace profile averages three saved rows and uses every third lateral sample. It displays the negative stored UPM phase sum divided by the product of 2π and the number of frame pairs. Empty CSV cells indicate undefined scores.
