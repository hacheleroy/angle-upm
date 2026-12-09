# Angle-UPM

Angle-domain ultrasound phase microscopy forms the UPM fields from the complex images for individual plane-wave transmissions. It applies a zero-sum weight across paired steering angles and uses the beamformer's usual receive apodization.

This repository accompanies *Angle-domain ultrasound phase microscopy on the output of standard plane-wave beamformers* by Henri Leroy.

## Rebuild the manuscript figures

All nine figures can be rebuilt on CPU from the point-target model and the supplied derived map arrays and score tables. From the repository root:

```bash
python -m pip install -r requirements-figures.txt
python paper/reproduce_figures.py
```

This writes PDF and PNG versions of Figures 1-9, regenerated theory tables, and a numerical-check/hash manifest to `results/paper_figures`. It requires neither raw recordings nor a GPU. [REPRODUCE.md](REPRODUCE.md) maps each figure to its source and gives the separate commands for reconstruction from the original RF/IQ recordings.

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

## Output convention

With the bundled delay-and-sum beamformer, positive stored `P_UPM` denotes motion away from the probe. The manuscript displays the negative of the stored phase sum divided by `2π` times the number of frame pairs, so positive displayed values indicate motion toward the probe.

## Citation and license

Software citation metadata is in [CITATION.cff](CITATION.cff). The code is distributed under the [MIT license](LICENSE). The delay-and-sum implementation builds on the processing conventions in [Angle-NSI](https://github.com/hacheleroy/angle_domain_NSI), also distributed under the MIT license. The original datasets are distributed by their respective providers.
