# Angle-UPM

Angle-domain ultrasound phase microscopy forms the UPM fields from the complex images for individual plane-wave transmissions. It applies a zero-sum weight across paired steering angles and uses the beamformer's usual receive apodization.

This repository accompanies *Angle-domain ultrasound phase microscopy on the output of standard plane-wave beamformers* by Henri Leroy.

The current manuscript is formatted as a Note: six main figures and four supplementary figures. The scripts retain the original eleven asset IDs and add the combined gate/noise figure as asset 12. See the [Note layout mapping](REPRODUCE.md#note-layout-11-december-2026) for current figure and table labels. The [v6 reproducibility release](https://github.com/hacheleroy/angle-upm/releases/tag/angle-upm-paper-v6) includes the final figure terminology, the corrected equation reference in Figure S2(a), and the simplified Figure 6 labels. It rebuilds the current figures directly, without a separate label-update archive. Scientific processing, inputs, thresholds and numerical results are unchanged from v5.

## Rebuild the manuscript figures

All ten figures used by the Note and its supplement can be rebuilt on CPU from the point-target model and the supplied derived map arrays and score tables. From the repository root:

```bash
python -m pip install -r requirements-figures.txt
python paper/reproduce_figures.py
```

This writes PDF and PNG versions of the ten current figures, the two historical standalone gate/noise figures, an extra unnumbered legacy code listing, regenerated theory tables, and a numerical-check/hash manifest to `results/paper_figures`. It requires neither raw recordings nor a GPU. [REPRODUCE.md](REPRODUCE.md) maps each figure to its source and gives the separate commands for reconstruction from the original RF/IQ recordings.

## CPU quick start

From a clean checkout, use Python 3.12. Create a virtual environment with `python -m venv .venv` and activate it before running:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest -q
python scripts/make_synthetic.py --frames 8 --out results/synthetic_smoke/rf.npy
python scripts/run_mbtrace.py --rf results/synthetic_smoke/rf.npy --cpu --preset synthetic --grids paper --out results/synthetic_smoke/run
```

The run writes its settings and scores to `summary.json` and maps to `arrays.npz`. For the full synthetic run, the experimental datasets, and the paper figures, see [Reproduce the paper](REPRODUCE.md).

## Controlled validation with Python SIMUS

The optional `angle_upm.simus` adapter calls the established SIMUS acoustic solver through [PyMUST](https://pypi.org/project/PyMUST/). It does not contain a new acoustic forward model. To repeat the known-coordinate localization/separation study:

```bash
python -m pip install -r requirements-validation.txt
python scripts/validate_simus_targets.py --out results/simus_validation
```

The saved reference results include the full separation curve, unmatched peaks, unequal amplitudes and both UPM phase-product conventions. The pair detector is applied before matching to target coordinates. The [supplementary SIMUS validation figure](paper/figures/fig_simus_validation.pdf) shows successful and failed pairs, the full separation curve and detector sensitivity. Supplementary Table S3 reports thresholds and axial offsets for both phase-product conventions. The [detection-versus-false-response figure](paper/figures/fig_simus_froc.pdf) and Supplementary Table S4 add a two-dimensional detector sweep and leave-one-noise-field-out selection. Run `python scripts/analyze_simus_froc.py` to repeat that analysis from the same bundled profiles. Run `python scripts/analyze_simus_sensitivity.py` to regenerate that analysis directly from the bundled derived profiles. At a training budget of 0.5 false responses per profile, held-out 80 micrometre complete-pair counts were 20/32 and 13/32 for Angle-UPM under the arXiv and Research Square conventions, with observed mean false counts 0.375 and 0.531. Our receive-UPM implementation and Doppler power recovered no pairs at this training budget. The pooled ranking changes with the budget and convention. The results show conditional close-pair separation, with failures at larger spacings; they do not establish a universal resolution limit. The main SIMUS direction figure uses a separate independent SIMUS scene with moving targets and static clutter.
Its fine-grid profiles support isolated-target direction and localization; the
120-micrometre coherent pair fails the fixed separation criterion. The original
`make_synthetic.py` example remains a legacy smoke test and is not used for the manuscript's SIMUS direction figure.

The longer mouse comparison uses contiguous fourfold recordings, fixed block filtering and calibration, and complex lag-one sums for conventional color Doppler. Its commands and figure sources are in [REPRODUCE.md](REPRODUCE.md).

## Output convention

With the bundled delay-and-sum beamformer, positive stored `P_UPM` denotes motion away from the probe. The manuscript displays the negative of the stored phase sum divided by `2π` times the number of frame pairs, so positive displayed values indicate motion toward the probe. This normalized phase-product sum is called the normalized signed UPM response. It is a signed active-pair fraction only under the ideal gate assumptions; arbitrary complex fields can have non-integer residues. It is not a calibrated velocity.

## Citation and license

Software citation metadata is in [CITATION.cff](CITATION.cff). The code is distributed under the [MIT license](LICENSE). The delay-and-sum implementation builds on the processing conventions in [Angle-NSI](https://github.com/hacheleroy/angle_domain_NSI), also distributed under the MIT license. The original datasets are distributed by their respective providers. PyMUST is an external optional dependency with its own LGPL license; it is not vendored into this repository.

The primary phase-product convention is pinned to the Methods of [arXiv:2505.21384v3](https://arxiv.org/abs/2505.21384v3) (16 March 2026; the ordering is already present in v1, 27 May 2025). The alternative is [Research Square v1](https://doi.org/10.21203/rs.3.rs-9488223/v1).

See [SUBMISSION_REVISION.md](SUBMISSION_REVISION.md) for the 10 December 2026 figure-numbering change.

The historical synthetic sign audit checks both DAS and mach on refined lateral sampling, with both product conventions and both offsets. The coarse-grid failure is retained and explained; no global sign correction is applied. A separate PD-mask core/rim analysis retains low Angle-UPM AUC in every tested core at the widest steering pair. These supporting diagnostics, their compact inputs and CPU plotting commands are documented in [REPRODUCE.md](REPRODUCE.md).


The sampling follow-up compares point-grid phases and signed means over the
original 20-micrometre cells. Saved profiles and a predeclared mouse 43 ROI
retain the original filtering, calibration and PD scoring references. Supporting
inputs, CPU scoring/plotting commands and full reconstruction protocols are in
[REPRODUCE.md](REPRODUCE.md). These are internal sampling diagnostics and do not
supply an independent vessel reference. The current SIMUS direction figure and fresh sign
audit use SIMUS; the earlier in-house synthetic folders are labelled historical.

The current SIMUS audit passes all 24 isolated-target sign checks, with
2-18 micrometre lateral errors. The 1-micrometre mouse43 ROI and signed
20-micrometre cell averages retain AUC below 0.5 under the fixed PD masks;
sampling alone does not explain the low AUC in that ROI. These results
support explicit sampling checks while leaving vessel-detection performance
unestablished. Both manuscript versions report these qualifications.
