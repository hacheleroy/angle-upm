# Angle-UPM reproducibility materials

This repository accompanies the manuscript. The original data providers distribute the raw channel recordings. The repository contains the analysis code and numerical reference outputs.

## Note layout (11 December 2026)

The Note has six main figures and four supplementary figures. Figure 1 combines the gate structure and matched-width noise sweep. The SIMUS direction scene, MBTrace, the original mouse 43 comparison and the quantitative steering analysis remain in the main text.

The original eleven rendering asset IDs are retained; the combined gate/noise figure is asset 12. Later references to Figures 1-11 in this guide refer to those historical asset IDs. Journal numbering is mapped here.

| Note/supplement label | Stable asset ID | Output stem |
| --- | --- | --- |
| Figure 1 | 12 | `fig_gate_noise` |
| Figure 2 | 4 | `fig_synthetic_direction` |
| Figure 3 | 6 | `fig_simus_froc` |
| Figure 4 | 7 | `fig_mbtrace_matched` |
| Figure 5 | 9 | `fig_ulm43_matched_maps` |
| Figure 6 | 8 | `fig_steering_span_paper` |
| Figure S1 | 2 | `fig03_width` |
| Figure S2 | 3 | `fig04_robustness` |
| Figure S3 | 5 | `fig_simus_validation` |
| Figure S4 | 10 | `fig_mouse_accumulation` |

The combined figure uses the same narrowband tables and saved 8,192-realization noise sweep as the earlier standalone figures. Run `python scripts/plot_gate_noise.py` to rebuild it alone, or use the full command below. Its numerical checks are saved in `paper/figures/gate_noise_checks.json` and in the full figure manifest. The [v6 reproducibility release](https://github.com/hacheleroy/angle-upm/releases/tag/angle-upm-paper-v6) includes the current terminology and all final figure-label corrections. Figure S2(a) cites Eq. (S19); Figure 6 uses Signed CNR and ROC AUC. The versioned archive rebuilds these figures directly, without a separate label-update ZIP. Scientific processing, numerical results and acquisitions are unchanged from v5.

Figure 5 shows the original 1,200-frame mouse 43 window beginning at frame 60,000. Conventional color Doppler, receive UPM and both uncalibrated and calibrated Angle-UPM use the same three transmits. The UPM maps share color limits and remain unmasked; their annotated CNR and AUC use the fixed full-angle PD masks. This is the same original window used in the steering analysis, rather than a new acquisition or independent vessel reference.

The former Appendix Tables A1 and A2 are Supplementary Tables S3 and S4; S1 and S2 contain the angular-moment and implementation summaries.

SIMUS scatterers advance between frames and are held fixed across transmits within each frame. The direction scene shows three moving target groups: two isolated scatterers and a coherent pair. Expected directions are recovered, but no method meets the complete 120-micrometre pair criterion in this scene. The RF localization/separation results exclude motion during sequential firing. Physical firing order and inter-transmit intervals were not independently verified for the experimental recordings, and their effect was not evaluated. The Note reports conditional sparse-target separation and internally referenced microbubble comparisons; it does not establish label-free vascular super-resolution.

## Rebuild all manuscript figures on CPU

From a clean checkout, use Python 3.12 and run:

```bash
python -m pip install -r requirements-figures.txt
python paper/reproduce_figures.py
```

The output directory is `results/paper_figures`; use `--out /another/directory` to change it. The build generates ten current manuscript PDF/PNG figure pairs and the two historical standalone gate/noise pairs, without LaTeX, a GPU, raw channel recordings or a separate download. The model is recalculated for Figures 1-3. The empirical figures are redrawn from compact derived inputs in `reference_results/presentation`, `reference_results/simus_validation` and `reference_results/mouse_accumulation`. Those inputs are the output of beamforming and temporal filtering, not raw data. Rebuilding the figures and repeating the full RF/IQ reconstruction are separate stages.

| Figure | Output stem | Source and validation |
| --- | --- | --- |
| 1 | `fig02_gate` | Recomputed point-target quadrature angles and gate supports from `paper/make_fig_data.py`. |
| 2 | `fig03_width` | Recomputed predicted and simulated widths; the six theory tables must agree numerically with `paper/data`. |
| 3 | `fig04_robustness` | Recomputed phase error, lateral motion and pair imbalance data. |
| 4 | `fig_synthetic_direction` | Independent PyMUST SIMUS direction/clutter scene, reconstructed at 2 micrometre lateral spacing. Saved maps and three-row profiles include conventional color-Doppler velocity on a separate right axis; common UPM color limits and positive flow toward the probe. Source and fixed-detector checks: `reference_results/simus_direction`. |
| 5 | `fig_simus_validation` | Independent PyMUST SIMUS RF; isolated target, successful 80 micrometre pair, failed same-depth 120 micrometre pair, full detection/unmatched-peak curves and threshold sensitivity. Source profiles and checks in `reference_results/simus_validation` and `reference_results/simus_sensitivity`. |
| 6 | `fig_simus_froc` | Equal-amplitude SIMUS profiles; resolved-pair/false-response envelopes and held-out noise selection under both phase-product conventions. All thresholds and Appendix Table A2 in `reference_results/simus_froc`. |
| 7 | `fig_mbtrace_matched` | Saved MBTrace maps and profiles; UPM values are checked against `reference_results/mbtrace-matched-profile.dat`. The added color-Doppler velocity profile is checked against `reference_results/presentation/color_doppler_profiles.csv`. |
| 8 | `fig_steering_span_paper` | Absolute scores from `fixed_mask_scores.csv`; calculated gap changes must agree with `paired_gap_changes.csv`. |
| 9 | `fig_ulm43_matched_maps` | Original mouse 43 window beginning at frame 60,000. Panel (a) uses the same three transmits as UPM (-11, 0, +11 degrees), with Kasai velocity `c0 * frame_rate * phase / (4*pi*fc)` and the three-transmit PD > -25 dB display mask. UPM maps are unmasked. Scoring retains the fixed nine-angle PD masks and phase reference; map CNR/AUC must agree with the saved table. |
| 10 | `fig_mouse_accumulation` | Contiguous 1x/4x recordings in mice 43 and 45, fixed display settings and initial full-angle PD scoring masks. `reference_results/mouse_accumulation` contains all three prefix durations and validates annotated metrics. |
| 11 | `fig_noise_matched_width` | `reference_results/angle_upm_noise/noise_sweep.csv`, with simulation settings in the adjacent JSON file. The nominal noiseless width is fixed. |
| 12 | `fig_gate_noise` | Combined gate structure and matched-width noise sweep, from the same regenerated narrowband tables and `reference_results/angle_upm_noise/noise_sweep.csv`; numerical check report in `paper/figures/gate_noise_checks.json`. |

`figure_manifest.json` records every figure hash, package versions, input-table hashes, the compact input hash and numerical checks. PDF creation timestamps are suppressed. The original map/statistical figures are drawn by `scripts/prepare_submission_figures.py`; `plot_simus_validation.py` and `plot_mouse_accumulation.py` draw the two additional validation figures. The build script also regenerates the theory panels. It checks the legacy code listing and saves it as an extra, unnumbered illustration; it is not part of the manuscript figure set. The current rendering manifest is `paper/figures/figure_manifest.json`; historical manifests in `reference_results` retain provenance for the unchanged analysis inputs. Font/rendering differences between platforms may affect file hashes; the numerical comparisons are checked independently of image hashes.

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

This reads `simus_direction`, `mbtrace_cal`, `ulm43_1200` and `ulm43_pair_11_iqplain` below the results directory. The exact input-field names, frame selections, units, display signs and mask conventions are given in the plotting source and output manifest. Below are the commands for full reconstruction.

### Conventional color-Doppler profiles in Figures 4(d) and 7(d)

The bundled supplement `reference_results/presentation/color_doppler_inputs.npz` includes the original `profile_phase` and `profile_pd` arrays from `results/simus_direction/arrays.npz` and `results/mbtrace_cal/arrays.npz`. They share each corresponding UPM lateral grid and three depth rows. The SIMUS scene was reconstructed anew at 2 micrometres; the MBTrace profile is unchanged. `color_doppler_profile_sources.json` records source-run hashes and the averaging definition.

At each lateral position, each row is accepted only where its PD exceeds -25 dB relative to the peak PD power in the corresponding saved map, matching panel (a)'s display reference. The circular mean uses the argument of the sum of accepted unit phasors. Velocity is that phase times `sound_speed * frame_rate / (4*pi*center_frequency)`, converted to mm/s, with the same sign as panel (a). These are equal-row means: the original lag-one correlation magnitudes were not saved, so this is not a power-weighted complex-correlation sum. It does not average wrapped phases across temporal frames. Empty positions and undefined circular means remain gaps.

The dashed green trace uses a separate right axis in mm/s, with the acquisition Nyquist limits (+/-23.696 mm/s); its zero aligns with the left UPM axis. UPM remains the unmasked arithmetic mean of the same three rows in normalized signed UPM response. The axes have different units and do not calibrate UPM as velocity. MBTrace retains every third lateral sample for all displayed curves; synthetic uses every sample. The full 8,002 conventional profile rows, accepted row counts and gaps are supplied in `reference_results/presentation/color_doppler_profiles.csv`. The CPU figure builder recalculates and checks them independently of the image hashes. Tests cover the circular mean across +/-pi and rejection of rows below the PD mask.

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
    python scripts/make_simus_scene.py --out results/simus_scene/rf.npy
    python scripts/run_mbtrace.py --rf results/simus_scene/rf.npy --preset synthetic --cpu --map-dx-um 2 --profile-dx-um 2 --c-values .32 --c-display .32 --out results/simus_direction
    python scripts/score_simus_scene.py --arrays results/simus_direction/arrays.npz --truth results/simus_scene/rf.json --out results/simus_direction/scores
    python scripts/run_mbtrace.py --rf "$MBTRACE" --out results/mbtrace_cal
    python scripts/diagnose_synthetic_sign.py --rf results/simus_scene/rf.npy --mach required --out results/simus_sign_diagnostic
    python scripts/validate_mach_angle_upm.py --preset mbtrace --rf "$MBTRACE" --max-frames 100 --wrap-diagnostic --out results/mach_mbtrace_wrap_products
    python scripts/run_angle_upm_noise.py --trials 8192 --seed 20261208 --out results/angle_upm_noise

    mkdir -p "$HOME/data/open-h-rf"
    for mouse in 43 10; do
      rf="$HOME/data/open-h-rf/mouse${mouse}_s60000_n1200.h5"
      python scripts/fetch_open_h_rf.py fetch "ulmshare/data/mouse_${mouse}_acquisition_1_zea.hdf5" \
        --start 60000 --frames 1200 --out "$rf"
      block=300
      if [[ "$mouse" == 10 ]]; then block=400; fi
      python scripts/run_mbtrace.py --rf "$rf" --max-frames 1200 --block-frames "$block" --svd-low 8 --iq-conj no \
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

The full-angle ULMShare examples explicitly preserve the stored IQ sign. Mouse 10 uses its 400-frame acquisition buffers; the archived exploratory mouse 10 run used 300-frame blocks, produced no defined background-mask scores, and is not used in a manuscript figure. The scored mouse 43 and 45 analyses retain their original 300- and 324-frame blocks.

## Reference outputs

| Manuscript result | Command or reference output |
| --- | --- |
| Point-target width and robustness (figures 1–3) | `python paper/make_fig_data.py`; tables in `paper/data/` |
| SIMUS flow direction (figure 4) | SIMUS scene and reconstruction above; fixed-detector scores and original parameters in `reference_results/simus_direction/` |
| Matched-width MBTrace comparison (figure 7) | MBTrace run above; `reference_results/mbtrace_cal/summary.json` and `reference_results/mbtrace-matched-profile.dat` |
| ULMShare steering-span comparison (figure 8) | Window replication and plotting commands above; `reference_results/ulm_window_replication/paired_gap_changes.csv` |
| Background threshold sensitivity | `scripts/score_background_sensitivity.py`; `reference_results/ulm_background_sensitivity.csv` |
| Beamformer and wrap diagnostics | `scripts/validate_mach_angle_upm.py`; `reference_results/mach_mbtrace_wrap_products/` |
| Matched-width noise sweep | `scripts/run_angle_upm_noise.py`; `reference_results/angle_upm_noise/noise_sweep.csv` |

The reference outputs include numerical summaries, score tables, compact derived map inputs and the MBTrace profile data used in the manuscript. The current figure set is built with `python paper/reproduce_figures.py`; the per-run `fig_maps.png` files are diagnostic displays. The MBTrace profile averages three saved rows and uses every third lateral sample. It displays the negative stored UPM phase sum divided by the product of 2π and the number of frame pairs. Empty CSV cells indicate undefined scores.

## Independent SIMUS RF validation (Figure 5)

```bash
python -m pip install -r requirements-validation.txt
python scripts/validate_simus_targets.py --out results/simus_validation
python scripts/plot_simus_validation.py --reference results/simus_validation --out results/paper_figures
```

`angle_upm.simus.simulate_points` calls `pymust.simus` for every frame/transmit, with real scatterer reflection coefficients. PyMUST 0.1.9 is pinned. It is also available through the package extra `python -m pip install -e '.[validation]'`. No MATLAB installation is required. RF synthesis and reconstruction run on CPU; this is separate from the fast saved-input figure rebuild.

The acquisition uses 128 elements (100 micrometre pitch, 80 micrometre width), 15.625 MHz centre frequency, 62.5 MHz sampling, 75% bandwidth, 1.5 transmit cycles, nine angles from -4 to +4 degrees, 40 frames at 1,000 Hz, and 6 mm/s axial motion through 11 mm depth. F-number is 1. The medium is homogeneous, without attenuation, elevation focusing or tissue clutter; the temporal filter is the identity. Nominal offsets are receive 0.32 and angle 0.05255018.

Pairs have 40, 80, 120, 160, 240, 320, 480 or 640 micrometre lateral separation and amplitude ratio 1 or 0.5. Four physical axial offsets (0, +11.848, -23.696 and -11.848 micrometres) vary the relative echo phase. These are not complex reflection coefficients. Each has a noiseless case and eight channel-noise realizations, seeded with 20261209 plus the realization index. White real RF-noise RMS is 2% of the noiseless isolated-target RF peak. Identical noise fields are reused for paired comparisons. The main figure's 32 conditions are four offsets by eight noise fields, not 32 independent experimental replications.

Peaks are found before truth matching. PD uses isolated-target peak-power normalization (height 0.20, prominence 0.10). Direction-aligned UPM uses `2*pi*(frames-1)` normalization (height 0.10, prominence 0.05). Minimum peak distance is 20 micrometres. Matching is one-to-one with tolerance `min(20 micrometres, separation/4)`. A complete correct pair needs both targets, an intervening valley no greater than half the weaker peak, and no unmatched or wrong-direction peaks anywhere in the 1.2 mm scoring region. A merged central peak counts as unmatched. Primary results use arXiv:2505.21384v3 (16 March 2026; the same ordering is present in v1, 27 May 2025); `_rs` columns use doi:10.21203/rs.3.rs-9488223/v1. Historical CSV method identifiers remain unchanged.

### Detector and axial-offset sensitivity (Figure 5 and Appendix Table A1)

The manuscript reports a post hoc sensitivity check on the same equal-amplitude acquisitions. From the bundled compact profiles, no RF or simulator is needed:

```bash
python scripts/analyze_simus_sensitivity.py
```

To rebuild those compact profiles after a full SIMUS run, use:

```bash
python scripts/analyze_simus_sensitivity.py --source results/simus_validation
```

Both modes write `threshold_scores.csv` (all 6,400 method/condition/threshold scores), `threshold_summary.csv`, `axial_offset_summary.csv` and `simus_sensitivity_table.tex` in `reference_results/simus_sensitivity`. The archive `profile_inputs.npz` contains derived profiles, not RF. Height and prominence are multiplied together by 0.5, 0.75, 1, 1.5 and 2. Every other detection rule is held fixed. All eight separations and both UPM conventions are retained. Counts at factor 1 must reproduce all 40 original method/separation counts exactly.

Appendix Table A1 reports all five methods at the 80 micrometre separation, by threshold and physical axial offset. The new Figure 5(b) is the specified noiseless 80 micrometre pair at +11.848 micrometre axial offset, rather than a selected noise realization. Both UPM methods pass the full detector, with residual lateral errors. The failed noiseless same-depth 120 micrometre pair remains visible in panel (c). Panel (f) shows the primary-convention threshold sweep. The full curve and both convention breakdowns remain available in the tables.

The CPU figure builder independently rescores the bundled profiles, checks the saved CSV files and regenerates the table in `results/paper_figures/simus_sensitivity/simus_sensitivity_table.tex`. That TeX file is the exact table included in both Overleaf projects. The revised PDF and PNG of Figure 5 are also committed in `paper/figures/`.

The runner saves `protocol.json`, `simulator.json`, `single_target_scores.csv`, `pair_scores.csv`, `separation_summary.csv`, `summary.json` and compact plotting profiles. Direct two-target SIMUS calls check linear superposition for two geometries (relative complex-field differences below 2e-6). Generated RF and cached beamformed bases are not distributed. A matching output directory resumes the calculation; the protocol must match. The reference tables retain all failures, including nonmonotonic UPM pair success. This is a sparse point-target validation of our reconstruction and detector, not the full optimized receive-UPM pipeline.

`score_existing_synthetic.py` reanalyzes saved profiles and the original `results/synthetic/rf.json` coordinates. That legacy data came from the original in-house model and are clearly distinguished from SIMUS results. Its outputs are in `reference_results/existing_synthetic_truth`.

## Detection versus false responses (Figure 6 and Appendix Table A2)

```bash
python scripts/analyze_simus_froc.py
python scripts/plot_simus_froc.py --out results/paper_figures
```

This CPU analysis reuses `reference_results/simus_sensitivity/profile_inputs.npz`; no new RF is generated. It crosses 105 height values with 16 prominence values (1,680 detectors per method, 2,150,400 profile/detector scores in total). Height and prominence vary separately. PD thresholds are twice the UPM values, with ranges extending to a no-detection setting. The minimum peak spacing, one-to-one assignment, localization tolerance, valley test and full 1.2 mm scoring region are unchanged.

False responses are unmatched positive peaks plus all wrong-direction peaks. They are counted per lateral profile, not per background pixel. A resolved pair meets both localization matches and the valley criterion, while additional responses are counted separately. A complete pair also has no false responses, exactly as in the primary analysis. Target recall, resolved-pair fraction and complete-pair fraction are all retained.

The compressed `operating_points.csv.gz` contains all 75,600 subset/method/detector aggregate outcomes (all eight spacings and their pooled subset). `budget_envelopes.csv` selects the detector with most resolved pairs at each mean false budget, breaking ties by more matched targets, fewer false responses, higher height and then higher prominence. These are post hoc envelopes, not independently validated operating points. Each point uses one detector across every condition in its subset.

`heldout_thresholds.csv` records each threshold chosen using seven noise fields and tested on the eighth; `heldout_summary.csv` pools all eight folds. Budgets 0, 0.125, 0.25, 0.5, 1, 2 and 4 are imposed on training data only. The observed held-out false counts can exceed them. All four physical axial offsets remain present in every fold: geometry, simulation assumptions and amplitude are not independently validated. No confidence intervals over independent biological replicates are inferred. Both conventions receive the same threshold search and selection rules.

At the 0.5 training budget, held-out complete-pair counts at 80 micrometres are 20/32 (Angle, arXiv) and 13/32 (Angle, RS), with mean false responses 0.375 and 0.531; the other methods recover no pairs. Pooled across separations, the resolved-pair counts are 178/256 and 153/256 for Angle, 136/256 under either receive convention, and 160/256 for Doppler power. Requiring zero additional responses per successful pair changes the Angle counts to 129/256 and 109/256; Doppler power stays at 160/256. At lower false budgets, Doppler power has the better pooled trade-off. These results do not support a general superiority claim.

The script verifies the cached scorer against all 6,400 original detector/profile settings. Unit tests also compare random height/prominence pairs against the public peak scorer and check exclusion of held-out data from threshold selection. The CPU figure builder repeats and verifies all FROC outputs, regenerates Table A2, and records their hashes in the figure manifest. `paper/figures/fig_simus_froc.pdf` and `.png` are the manuscript figure.

## Longer contiguous mouse accumulation (Figure 10)

Install the data readers in addition to the GPU requirements:

```bash
python -m pip install huggingface_hub==2.6.0 hdf5plugin==7.1.0
mkdir -p "$HOME/data/open-h-rf"
rf43="$HOME/data/open-h-rf/mouse43_s60000_n4800_pair11.h5"
rf45="$HOME/data/open-h-rf/mouse45_s54108_n5184_pair11.h5"
python scripts/fetch_open_h_rf.py fetch ulmshare/data/mouse_43_acquisition_1_zea.hdf5 \
  --start 60000 --frames 4800 --angles '0,11' --resume --out "$rf43"
python scripts/fetch_open_h_rf.py fetch ulmshare/data/mouse_45_acquisition_1_zea.hdf5 \
  --start 54108 --frames 5184 --angles '0,11' --resume --out "$rf45"
python scripts/run_mbtrace.py --rf "$rf43" --max-frames 4800 --block-frames 300 \
  --svd-low 8 --iq-conj no --grids paper,map --c-values .32 --c-display .32 \
  --cross-depth-mm 9.5 --calibration-frames 1200 --accumulation-frames 1200,2400,4800 \
  --require-gpu --out results/mouse43_accumulation
python scripts/run_mbtrace.py --rf "$rf45" --max-frames 5184 --block-frames 324 \
  --svd-low 8 --iq-conj no --grids paper,map --c-values .32 --c-display .32 \
  --cross-depth-mm 9.5 --calibration-frames 1296 --accumulation-frames 1296,2592,5184 \
  --require-gpu --out results/mouse45_accumulation
python scripts/analyze_mouse_accumulation.py --results results --references results
python scripts/plot_mouse_accumulation.py --out results/paper_figures
```

The scoring references are the original full-angle runs `results/ulm43_1200` and `results/ulm45_replication/reference` generated above; the short-window reconstructions are not regenerated as new scoring masks. There are nine angles in the mouse 43 reference and seven in mouse 45. The new prefix files store PD power, the complex lag-one sum and all UPM sums. The argument of the accumulated complex correlation supplies CFI; wrapped phase images are never averaged. The number of pairs excludes boundaries between temporal-filter blocks (1,196/4,784 for mouse 43 and 1,292/5,168 for mouse 45).

All three durations per animal are retained in the compact inputs and score table. Figure 10 shows the first quarter and full length. PD is divided by frame count and displayed relative to a common longest-prefix peak mean power within each animal; the CFI display mask is -25 dB using that reference. All velocity panels use +/-37 mm/s. UPM is divided by `2*pi*n_pairs`, shown unmasked at +/-0.03, positive toward the probe. No spatial smoothing is applied. Phase calibration is fitted to the first quarter and frozen. The scores retain the original full-angle masks (> -20 dB flow, < -35 dB background) and phase reference, and remain internally defined diagnostic comparisons, not vessel truth.

See [SUBMISSION_REVISION.md](SUBMISSION_REVISION.md) for the 10 December 2026 figure-numbering change.

## Historical legacy synthetic sign diagnostic

The original 40-by-41 comparison grid has 102.564 micrometre lateral spacing. It misses the narrow isolated-target responses: its nearest lateral points are 30.769 and 41.026 micrometres from the two isolated targets. The archived coarse comparison is retained in `reference_results/mach_synthetic`; its old automatic check examined only mach. The corrected validator checks every beamformer and records the UPM peak coordinates, local Kasai sign and PD support. A coarse-grid run can therefore fail explicitly; it should not be used as a reliable direction-validation pass.

The focused follow-up reuses the original 40-frame RF, without generating new RF. It adds a 2 micrometre lateral lattice around the target groups, retains all original grid points and depths, and freezes the coarse-grid clutter projector. It evaluates both phase-product conventions at angle offsets 0.10 and 0.0526, with shared and separate mach projectors. All 24 isolated-target/configuration checks recovered the expected direction; lateral errors were 4-16 micrometres. These are repeated checks of one acquisition, not independent trials. The coherent pair is reported separately and does not establish two-target separation. Neither the beamformer nor UPM sign formula was changed.

The derived maps, coordinates, exact protocol, historical comparison maps and all scored rows are in `reference_results/synthetic_sign_diagnostic`. Rebuild its diagnostic figure on CPU:

```bash
python scripts/diagnose_synthetic_sign.py \
  --replot reference_results/synthetic_sign_diagnostic \
  --out results/synthetic_sign_diagnostic_plot
```

For a full fresh GPU reconstruction, after the legacy RF is available:

```bash
python scripts/diagnose_synthetic_sign.py \
  --rf results/synthetic/rf.npy --mach required \
  --out results/synthetic_sign_diagnostic
```

The original RF SHA-256 is `6c8cd246f7fdc118a73249ab19d6f79caa2c8d092e1f27f4fa2d8723ee4db823`; it is not distributed. `--saved-comparison results/mach_synthetic/arrays.npz` optionally includes the historical coarse comparison in the output. A required but unavailable mach reconstruction fails with an explicit incomplete status. The saved-map CPU plot requires no RF or GPU.

## PD-mask core/rim AUC sensitivity

This analysis uses the eight original mouse windows, at receive offset 0.32 and the narrowest/widest steering pairs. The full-angle PD flow mask (> -20 dB) is partitioned into eroded cores and remaining rims. Every stratum uses the unchanged < -35 dB background pixels. Erosions use one, two or three iterations of a 3-by-3 square, and physical radii of 20, 40, 80, 120 and 160 micrometres. Physical distance is measured between pixel centres with the actual 20-by-100 micrometre map spacing. Outside the image is non-flow. No threshold fitting or beamforming occurs.

The compact `core_rim_inputs.npz` stores the two fixed masks and exact integer U-statistic counts for every original flow pixel and method, conditional on the unchanged background. This preserves ties and allows all erosions and conditional AUCs to be recalculated without full UPM maps. It cannot redefine the background threshold or supply vessel truth. Original map hashes are in `protocol.json`.

```bash
python scripts/analyze_mask_core_rim.py \
  --reference reference_results/mask_core_rim \
  --out results/mask_core_rim
```

To rebuild the compact inputs from the full saved runs:

```bash
python scripts/analyze_mask_core_rim.py --results results --out results/mask_core_rim
```

All 48 baseline conditions reproduce the saved float32-rank AUC calculation. The new exact-integer calculations are checked against float64 rank sums, including every nonempty core and rim; their weighted mean equals the whole-mask AUC. Small differences from saved AUCs (at most 0.000020) come from the original float32 rank-sum precision and are retained in `baseline_checks`. The original score tables are unchanged.

At ±11 degrees, two square erosions retain 79.6-88.9% of flow pixels. Angle-UPM core AUC is 0.392-0.438 before calibration and 0.391-0.450 after calibration, below 0.5 in every scoreable window. Core AUC is lower than rim AUC in six of seven windows before calibration and five after calibration. Angle-UPM core AUC stays below 0.5 for all tested erosions. The eighth window has no eligible background and remains undefined. The figure and 816-row score table retain every setting and failure.

These geometric cores are not independently identified vessel centres. The result does not support attributing low AUC mainly to mask-boundary penalties, but does not identify noise, displacement or phase errors as its cause. Internally defined signed-CNR improvements and reduced background fluctuations remain valid observations. An independently estimated localization reference would address a different question.

## SIMUS direction scene with static clutter (Figure 4)

The Figure 4 RF is independently simulated with PyMUST SIMUS 0.1.9, using the
same array and acoustic parameters as the controlled pair study. Its 40 frames
contain isolated targets at x=-0.8 mm, z=10.85 mm, moving away at 8 mm/s, and
x=0.4 mm, z=11.15 mm, moving toward the probe at 6 mm/s. The coherent pair is
at x=1.20 and 1.32 mm, z=10.90 mm, moving away at 6 mm/s. There are 150 static
scatterers with x uniform over +/-3 mm, z uniform over 8-14 mm and Gaussian
reflection coefficients of standard deviation 20; target coefficients are 1.
The fixed seed is 0. Real RF noise has RMS 2% of the noiseless isolated-target-A
RF peak. All scatterers are simulated together for every frame and transmit.

The compounded-U clutter projector is fitted at 40 by 41 spatial points and
retains singular modes 2-40, numbered from 1. It is applied unchanged to all
UPM fields. Maps and profiles use 2 micrometre lateral spacing; depths retain
100 micrometre spacing, with profile rows 10.9, 11.0 and 11.1 mm. Receive offset
is 0.32 and matched angle offset is 0.0526. Calibration retains 1-mm smoothing.
The fixed detector has the height, prominence and coordinate rules described
for the controlled study. Three-row profiles are averaged before detection.
The isolated-target peak-power reference is the mean of the two isolated
profile maxima. No detector or target position was adjusted to these results.

Maximum isolated-target localization errors are 6 micrometres for receive UPM
and 4 micrometres for Angle-UPM. Neither UPM method, calibrated Angle-UPM nor
power Doppler meets the complete 120-micrometre pair criterion. This scene
supports direction and isolated-target localization, not 120-micrometre
separation. Figures 5-6 and their independent controlled pair study are unchanged.

The reproducible scene RF SHA-256 is
`933dab601f8436f5e2611334492964d0739e8151655fe7fc0e41a0acdd9e641e`
in the reference environment. The parameters, scatterers, full-run hashes and
fixed-detector scores are in `reference_results/simus_direction`. Raw RF is not
bundled. Recompute all coordinate scores on CPU from the saved three-row profiles:

```bash
python scripts/score_simus_scene.py \
  --arrays reference_results/simus_direction/reconstruction_profiles.npz \
  --truth reference_results/simus_direction/truth.json \
  --out results/simus_direction_scores
```

To replace only Figure 4 inputs after a new full scene reconstruction, leaving
the other bundled manuscript inputs in place:

```bash
python scripts/collect_simus_scene.py \
  --arrays results/simus_direction/arrays.npz \
  --summary results/simus_direction/summary.json \
  --truth results/simus_scene/rf.json \
  --out results/presentation_simus
```

The `synthetic__` field prefix and `synthetic` preset name are retained for
compatibility; the acoustic source of the current manuscript Figure 4 is SIMUS.
The old `synthetic_gpu`, `existing_synthetic_truth`, `mach_synthetic` and
`synthetic_sign_diagnostic` reference folders preserve earlier in-house fixtures.
They are historical diagnostics and are not the current Figure 4 or SIMUS sign audit.

## Lateral sampling: saved profiles and mouse 43 ROI

```bash
python scripts/analyze_sampling_profiles.py \
  --reference reference_results/sampling_profiles --out results/sampling_profiles
python scripts/analyze_sampling_roi.py \
  --reference reference_results/sampling_roi --out results/sampling_roi
```

These commands need no RF or GPU. They recompute AUC and signed CNR under fixed
full-angle PD masks and Kasai direction references, and redraw the supporting
sampling plots. The paper figure builder performs the same numerical checks.
Original 20-micrometre cells retain their labels at every finer sampling phase.
Signed UPM is integrated over each cell before taking magnitudes for cell-mean
AUC. Edge cells without complete integration support are excluded. Subpixels
and grid phases are correlated descriptive samples, not independent trials.

The saved profiles use their original 2-micrometre lattice, nine transmits or
the broadside plus narrowest/widest pair, and all three original depth rows.
All shared points agree exactly with the archived 20-micrometre maps. At +/-11
degrees, uncalibrated Angle-UPM AUC is 0.460907 on the native profile lattice
and 0.419885 for signed means over 20-micrometre cells. Coarse-grid phase changes
the score but neither operation raises this profile AUC to 0.5.

The separate ROI uses mouse 43, frames 60000-61199, with -11, 0 and +11 degree
transmits and the stored IQ sign. It spans the full -9 to +9 mm lateral field
and nine original depth rows from 9.1 to 9.9 mm. Its 1-micrometre lateral lattice
retains every original 20-micrometre point. Four 300-frame blocks, the eight-mode
cutoff, original 181 by 91 filter-design grid and 1-mm calibration smoothing
are unchanged. Projectors and calibration are fitted once and frozen for all
sampling comparisons. The ROI and thresholds were fixed before inspecting its
UPM output. A fresh coarse reconstruction is compared with the archive and with
the shared points on the refined lattice. Point grids at 1, 2, 4, 5, 10 and
20 micrometres and signed cell integration are reported separately.

To repeat the reconstruction from an existing downloaded three- or nine-transmit
mouse43 subset beginning at frame 60000:

```bash
python scripts/run_sampling_roi.py \
  --rf "$HOME/data/open-h-rf/mouse43_s60000_n1200.h5" \
  --reference results/ulm43_1200/arrays.npz \
  --saved-wide results/ulm43_pair_11_iqplain/arrays.npz \
  --out results/sampling_roi
```

This reconstruction uses CuPy; `--cpu` explicitly selects NumPy. It does not
change the acquisition or the original maps used in the steering and window
comparisons. PD masks remain internal references, not vessel truth.


### ROI outcome and current SIMUS sign audit

In the predeclared ROI, native 1-um AUC is 0.477673 for receive UPM,
0.463483 for Angle-UPM and 0.466750 after calibration. The uncalibrated
20-um point-grid phase range is 0.452981-0.477069. Signed 20-um cell-mean
AUCs are 0.459676, 0.443191 and 0.458564, respectively, using 5,304 flow
cells and 411 background cells. Using integration step 2 instead of 1 um
changes these cell-mean AUCs by at most 0.0021. All coarse/fine shared values
agree exactly; fresh coarse maps differ from the archive by at most
4.1e-9 normalized signed UPM response. Neither finer sampling nor signed cell averaging
raises AUC to 0.5 in these profiles or this ROI. This restricted sampling
check does not replace the whole-map and repeated-window comparisons.

The fresh sign audit uses the same SIMUS RF as Figure 4. All 24 isolated-target
checks across DAS/mach, arXiv/RS products, angular offsets 0.10/0.0526 and
shared/own mach projectors recover the expected direction, with lateral errors
2-18 um. The coarse grid gives wrong-sign or weak-power peaks, all retained
in the scored rows. Coarse/fine fields agree exactly at shared points. No
beamformer kernel or global sign formula was changed. The coherent pair is
not counted as resolved. Rebuild its diagnostic plot on CPU:

```bash
python scripts/diagnose_synthetic_sign.py \
  --replot reference_results/simus_sign_diagnostic \
  --out results/simus_sign_diagnostic_plot
```

The CPU figure build also reconstructs the two supporting sampling
plots and current SIMUS sign plot, verifies every saved sampling/scene score,
and records their hashes separately from the current and historical presentation assets.
