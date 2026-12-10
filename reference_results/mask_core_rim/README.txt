PD-MASK CORE/RIM SENSITIVITY — 10 DECEMBER 2026

This is a descriptive post hoc analysis of the original eight mouse windows,
at receive offset 0.32 and the narrowest/widest steering pairs. No beamforming
or threshold fitting was performed. Full-angle PD flow and background masks
are held fixed within each window. Cores are geometric erosions of the PD
flow masks; the remainder is the rim. Neither is independently identified
vessel truth.

For the primary two-pixel erosion at ±11 degrees, uncalibrated Angle-UPM core
AUC is 0.392-0.438 and calibrated core AUC is 0.391-0.450. All seven scoreable
windows remain below 0.5, and core AUC is lower than rim AUC in six windows
before calibration and five after calibration. The retained flow fraction is
79.6-88.9%. The eighth window has no eligible background and is kept undefined.
All tested pixel/physical erosions retain Angle-UPM core AUC below 0.5.

This does not support attributing the low AUC mainly to a narrow response in
a broader PD mask. It does not identify noise, displacement or phase errors
as its cause. The two animals and repeated within-animal windows do not
supply independent pixel-level replicates.

core_rim_inputs.npz stores each window's fixed flow/background masks and,
for every original flow pixel, exact integer comparisons against the fixed
background scores. It preserves ties and permits any new erosion to be
scored with the same background. It cannot change the background definition
or recover the original UPM amplitudes. No raw recording is bundled.

protocol.json records geometry, source-map hashes, all baseline comparisons
and precision differences. Every nonempty stratum was checked against a
separate float64 rank calculation. The core/rim weighted AUC exactly equals
the whole-mask AUC. Saved older float32 rank sums differ by at most 0.000020;
the original published score tables have not been replaced.

See REPRODUCE.md for original-data preparation and compact-input CPU commands.
core_rim_scores.csv retains all 816 rows, including undefined conditions.
