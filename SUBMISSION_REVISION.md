# Manuscript revision: 10 December 2026

The manuscript has eleven figures. The former code-listing illustration was removed; former Figures 2-12 are now Figures 1-11. README.md, REPRODUCE.md and the figure builder's manifest use the current numbering. Original output filenames are retained.

The builder still checks and saves the legacy listing as an extra, unnumbered illustration. It is recorded separately from the eleven manuscript figures in figure_manifest.json.

This revision follows public commit c1261a633e5eeb2614614f36c8e58bffb7c4a58e. Scientific processing code, simulated and experimental inputs, thresholds, numerical results and plotted data are unchanged. The full-angle ULMShare examples now explicitly use --iq-conj no. The optional mouse 10 example uses its 400-frame buffers; this does not replace or relabel the archived exploratory result. Mouse 10 contributes no manuscript figure or quantitative score.

The paired submission packages also include the corrected PMB Figure 6 asset, bibliographic corrections and a formal ULMShare dataset citation. The cover letter states that the manuscript is not under consideration elsewhere, as confirmed by the author.

The subsequent sign-diagnostic update adds a controlled lateral-grid refinement, automatic checks of both beamformers at the actual UPM peak, and the supporting code and results. It also adds a post hoc core/rim stratification of the fixed PD masks. Both manuscript versions report the sign check and core/rim outcome; their eleven main figures and original headline numerical results are unchanged. The new diagnostic figures are supporting repository outputs. Every underlying field and acquisition is retained; no new RF was synthesized for these diagnostics.


The subsequent sampling/SIMUS revision replaces Figure 4's in-house RF with a
direct PyMUST SIMUS scene and uses 2-micrometre lateral sampling for both maps
and profiles. Fixed-detector truth scores are recomputed, without retuning.
It adds saved-profile and mouse43 ROI sampling comparisons, preserving the
original masks, projectors, calibration procedure and map coordinates. The
fresh synthetic DAS/mach audit uses the new SIMUS RF under both conventions.
Historical fixture outputs remain explicitly labelled. The controlled SIMUS
pair study, MBTrace analysis, original mouse steering/window scores and noise
sweep are unchanged; current source and hash manifests identify the replacement.
