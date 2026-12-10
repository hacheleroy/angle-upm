SIMUS DIRECTION AND CLUTTER SCENE - 10 DECEMBER 2026

Figure 4 now uses PyMUST SIMUS 0.1.9 RF, independently simulated at every
frame and transmit. The fixed scene has four moving targets and 150 static
scatterers. See truth.json and rf_protocol.json for positions, velocities,
scatterer coefficients, seed and acoustic parameters. Real Gaussian RF
noise has standard deviation 2% of the noiseless isolated-target-A RF peak.
The entire scene is simulated directly; RF from different automatically
chosen frequency grids is not combined.

The 40-frame reconstruction fits a temporal projector on compounded U at
40 by 41 spatial points and retains one-based singular modes 2-40. Maps and
three-row profiles use 2-um lateral and 100-um depth sampling. The profile
rows are at 10.9, 11.0 and 11.1 mm. All angular fields use the same projector.
Receive c=0.32 and matched angular c=0.0526. Calibration retains the standard
1-mm smoothing procedure. No detector parameter or coordinate was adjusted
after inspecting these outputs.

At the fixed height/prominence and 20-um matching tolerance, the isolated
targets have maximum errors 6 um for receive UPM and 4 um for Angle-UPM.
Neither method, calibrated Angle-UPM nor Doppler power meets the complete
120-um pair criterion. The scene demonstrates isolated-target direction
and localization; it does not demonstrate 120-um separation.

reconstruction_profiles.npz preserves the raw three-row profiles needed to
repeat the scoring without RF or a GPU. profile_inputs.npz contains the
normalized, depth-averaged scoring profiles. The maps used in Figure 4 are
bundled in reference_results/presentation/presentation_inputs.npz.
The original full reconstructed arrays and raw RF are not distributed;
their hashes and reconstruction settings are preserved in the summaries.
REPRODUCE.md gives RF generation, reconstruction and CPU scoring commands.
