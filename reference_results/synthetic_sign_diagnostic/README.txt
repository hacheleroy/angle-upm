SYNTHETIC UPM SIGN DIAGNOSTIC — 10 DECEMBER 2026

Finding
The coarse-grid DAS sign discrepancy is reproduced. Refining lateral sampling
recovers the expected sign for both isolated targets with both DAS and mach.
No global UPM sign reversal or change to the beamformer is supported by this check.

What was tested
The original RF file was read without modification; no new RF was simulated.
RF SHA-256: 6c8cd246f7fdc118a73249ab19d6f79caa2c8d092e1f27f4fa2d8723ee4db823
Forty frames, 128 elements, nine angles from -4 to +4 degrees, 1000 frames/s.
The two isolated targets move away at 8 mm/s and toward the probe at 6 mm/s.
The coherent two-target group is retained in the tables but is not used as
evidence that two targets were resolved.

The original lateral grid has 102.564 um spacing. Its nearest points miss the
isolated targets by 30.769 and 41.026 um. The idealized full gate widths at
c_theta=0.10 are 45.634 and 32.698 um; at c_theta=0.0526 they are 24.004 and
17.199 um. These are model predictions, not measured resolution limits.

The controlled refinement adds a 2 um lateral lattice within 250 um of each
target group and retains every original grid point and all 41 original depths.
The coarse-grid DAS clutter projector is held fixed. Fields at all shared grid
points agree exactly before and after refinement. A separate mach projector,
fitted on its coarse field and frozen on its refined grid, is also tested.

Fresh reconstructions
Both beamformers were reconstructed in the existing WSL GPU environment. The
runner checks that mach-beamform is version 0.1.3. Both phase-product conventions
(arXiv and Research Square), both offsets (0.10 and 0.0526), and both shared and
own mach projectors give the correct direction for the two isolated targets.
All 24 target/configuration checks pass, with lateral errors of 4-16 um.
These are repeated checks of the same RF realization, not 24 independent trials.
An independent NumPy DAS rerun reproduced the coarse failure and refined success.

Primary convention, c_theta=0.10, frozen own projectors:
method       target    refined signed fraction    lateral error (um)
repo_das     isolated_A    -0.631028                  10.0
repo_das     isolated_B     0.719757                   8.0
mach         isolated_A    -0.593691                   8.0
mach         isolated_B     0.712273                   6.0

Why the original check was misleading
1. It selected the largest absolute UPM value in a broad target region on a
   grid too coarse to sample the narrow response. For target A, DAS selected
   +0.04555 at x=-0.76923 mm, z=10.9 mm instead of the strong negative response
   between lateral grid points. The refined maximum is about -0.631 at x=-0.790 mm.
   The original wrong-sign sample is unchanged by refinement; the missing
   strong response is now sampled. Weak wrong-sign residues remain in the maps.
2. The automatic failure condition inspected only mach, omitting DAS.
3. It compared Kasai at the PD peak with UPM at a different pixel. The apparent
   DAS pass for target B selected a UPM peak with only 0.0014% of global peak PD,
   and its local Kasai sign was wrong. The historical mach target-A peak also
   had only about 0.56% of peak PD. These should not be counted as robust passes.

Diagnostic code changes
- Check every reported beamformer, including DAS.
- Save the UPM peak coordinates, magnitude, PD support and Kasai sign at that
  same pixel, plus distance from the nearest true target sample.
- Reject a nominal sign pass outside the existing 1%-of-peak PD comparison support.
- Add a controlled refinement runner that holds depths and filtering fixed,
  evaluates both conventions and offsets, and fails explicitly if fresh mach
  is required but unavailable. The coarse historical failures are retained.
- Four regression tests cover the omitted DAS failure, different-pixel phase
  check, weak-power false pass and selected-peak reporting. Those four tests
  and the seven existing UPM algebra tests pass (11 tests total).

Manuscript implications
A short Methods/Results clarification is appropriate. The original coarse-grid
mach sign statement should be supported by this finer-grid, same-pixel check.
Mention lateral sampling among the practical transfer checks. No change is
needed to the physical sign convention, beamformer formulas, headline SIMUS
separation counts, mouse analyses, noise results or existing figure colors.
The MBTrace reconstruction sensitivity remains a separate limitation; this
diagnostic does not remove its low UPM map correlation.

The associated Methods, Results and practical sampling note are included in both manuscript drafts. This folder preserves the original audit data. See REPRODUCE.md for CPU figure rebuilding and full RF reconstruction commands.
