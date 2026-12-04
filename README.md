# angle-upm

Angle-domain ultrasound phase microscopy (Angle-UPM): the three UPM fields
(zero-mean and two DC-offset) are formed across the steering angles of coherent
plane-wave compounding, from per-angle images of a standard delay-and-sum
beamformer, instead of with receive apodizations.

> **Private research code.** UPM (Kou et al.) is the subject of a provisional
> patent application by its inventors. Check with the EPFL Technology Transfer
> Office before sharing this code or its results outside the lab.

## What is in the repository

```text
src/angle_upm/
  core.py         UPM phase sums (arXiv and Research Square conventions), angle fields,
                  SVD temporal projector, Kasai colour Doppler, closed-form gate
  beamform.py     plane-wave DAS mirroring angle_domain_NSI/src/doppler_mbtrace.py
                  (same demodulation, delays, F-number aperture, receive half-aperture split);
                  returns U, Z_angle and Z_receive; CuPy or NumPy; voxel blocks
  synthetic.py    synthetic MBTrace-like RF (static clutter + moving point targets)
  model.py        narrowband point-target model used in the paper
  analysis.py     -6 dB peak widths and matching (same conventions as angle_domain_NSI)
scripts/
  run_mbtrace.py  MBTrace (or synthetic) pipeline: beamforming, SVD, Angle-UPM,
                  receive UPM, colour Doppler, metrics and figures
  make_synthetic.py
paper/
  make_fig_data.py  regenerates the data/fig_*.dat files used by the Overleaf paper
                    (the LaTeX sources live on Overleaf: Angle-UPM and Angle-UPM_arxiv)
tests/            algebra tests and an end-to-end CPU test on synthetic data
```

## Setup on Windows with WSL2 and an NVIDIA GPU

1. **WSL2 + Ubuntu** (PowerShell as administrator): `wsl --install -d Ubuntu-24.04`, then reboot.
2. **NVIDIA driver**: install the latest Windows driver for your GPU. WSL uses it directly;
   check inside Ubuntu with `nvidia-smi`. Do not install a Linux display driver in WSL.
3. **Tools in WSL**:
   ```bash
   sudo apt update && sudo apt install -y git python3-venv python3-pip
   ```
4. **Repository location.** On the lab computer the repository is
   `C:\Users\hjleroy\Documents\Projects\Angle_UPM\angle-upm`, i.e.
   `/mnt/c/Users/hjleroy/Documents/Projects/Angle_UPM/angle-upm` from WSL.
   Keep large data (MBTrace) in the WSL home for speed. On another machine:
   ```bash
   git clone https://github.com/<your-account>/angle-upm.git
   cd angle-upm
   ```
5. **Python environment**:
   ```bash
   python3 -m venv ~/.venvs/angle-upm
   source ~/.venvs/angle-upm/bin/activate
   pip install -r requirements.txt            # CPU: NumPy/SciPy/Matplotlib/pytest
   pip install -r requirements-gpu.txt        # GPU: CuPy (CUDA 12) + mach
   python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), 'GPU(s)')"
   ```
6. **Checks** (CPU, about 10 s): `python -m pytest -q`

## Data

The Open-NSI MBTrace acquisition (Kou et al. 2024) is on the
[Open-NSI Box share](https://uofi.box.com/s/8w3igtnilb7uilr2jxh07jln6j6f3opx)
(`ExampleData/MBTrace.mat`). Either download it manually, or use the fetch script
of the Angle-NSI repository:

```bash
git clone https://github.com/hacheleroy/angle_domain_NSI.git ~/angle_domain_NSI
python ~/angle_domain_NSI/scripts/fetch_datasets.py --dataset mbtrace --data-root ~/data
# -> ~/data/Open-NSI/Basic/data/MBTrace.mat
```

The first run converts the MAT file to `MBTrace.npy` next to it (memory-mapped afterwards).

## Run

Synthetic smoke test (CPU, under a minute):

```bash
python scripts/make_synthetic.py --out results/synthetic/rf.npy
python scripts/run_mbtrace.py --rf results/synthetic/rf.npy --cpu --preset synthetic \
       --c-values 0.05,0.1,0.2 --out results/synthetic
```

MBTrace (GPU; a few minutes):

```bash
python scripts/run_mbtrace.py --rf ~/data/Open-NSI/Basic/data/MBTrace.mat --out results/mbtrace
```

Useful options: `--c-values 0.02,0.05,0.1,0.2,0.32`, `--c-display 0.1`,
`--map-dx-um 20`, `--profile-dx-um 2`, `--max-frames 100` (quick run),
`--block-voxels 8192` (lower it if the GPU runs out of memory), `--cpu`.

Outputs in `--out`:

| File | Content |
|---|---|
| `summary.json` | settings, timings, per-method metrics (direction agreement with colour Doppler, matched trace widths at the cross-section, Research Square vs arXiv convention difference) |
| `arrays.npz` | power Doppler, Kasai phase and UPM maps on the three grids, for every c |
| `fig_maps.png` | power Doppler, colour Doppler, receive UPM, Angle-UPM |
| `fig_profiles.png` | lateral profiles at the cross-section depth (11 mm) |
| `fig_c_sweep.png` | mean matched trace width versus DC offset |

## Conventions

* Fields: `S_zm = Z`, `S_dc1 = Z + cU`, `S_dc2 = -Z + cU`; for Angle-UPM `Z = sum_k sign(theta_k) B_k`.
* `P_UPM = (P3 + P4) - (P1 + P2)` as in the Methods of arXiv:2505.21384. With this
  beamformer, a target moving away from the probe gives `P_UPM > 0`.
* The Research Square version pairs the DC fields of frame n+1 with the null field of
  frame n in P3 and P4. It matches the arXiv ordering in the point-target model but
  not in general; `run_mbtrace.py` reports both for `--c-display`.
* The SVD clutter filter is a temporal projector computed from the DAS Casorati matrix
  of the paper grid (cut-offs 10 and 349 for 400 frames, as in Open-NSI) and applied to
  every field and grid, which keeps `S_dc1 = Z + cU` after filtering.

## Paper

`python paper/make_fig_data.py` regenerates the figure data of the Overleaf projects
(`Angle-UPM` for PMB, `Angle-UPM_arxiv` for arXiv). Overleaf Premium can also sync a
project with a GitHub repository (Menu > GitHub) if you want the LaTeX under version control.

## Running analyses with an agent

From WSL, inside this repository, Claude Code can run the scripts on the GPU,
read `summary.json` and iterate. Point it to this README and to `scripts/run_mbtrace.py`.
