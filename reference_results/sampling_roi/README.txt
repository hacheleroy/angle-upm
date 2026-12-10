MOUSE43 ROI SAMPLING CHECK - 10 DECEMBER 2026

The ROI and protocol were fixed before reconstruction: the entire -9 to +9 mm
lateral field, nine depth rows at 9.1-9.9 mm, frames 60000-61199 and transmits
-11, 0 and +11 degrees. A 1-um lattice retains every archived 20-um coordinate.
The original full-angle PD masks and Kasai directions label the same physical
cells. Temporal filtering and calibration are frozen across all samplings.
filtering.npz stores the four projectors and full-grid calibration field.
See protocol.json, summary.json and REPRODUCE.md for all settings and hashes.

Point-grid phases and signed 20-um cell means are distinct comparisons.
The signed mean is computed before the magnitude used for AUC. Boundary
cells without complete integration support are excluded. Every score is
recomputed from roi_inputs.npz by analyze_sampling_roi.py. No raw RF is
required for the CPU score/figure rebuild. PD masks remain internal references;
correlated subpixels and phases do not supply independent vessel observations.

The original steering/window maps are not replaced by this restricted ROI.
The report records original-vs-fresh coarse correlations and the maximum
difference at shared coarse/fine coordinates, without hiding discrepancies.
