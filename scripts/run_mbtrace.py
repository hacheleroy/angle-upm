#!/usr/bin/env python3
"""Angle-UPM vs receive UPM vs colour Doppler on the Open-NSI MBTrace acquisition.

Beamforming mirrors angle_domain_NSI/src/doppler_mbtrace.py. Three grids are used:
  paper    120 x 170 grid of the Angle-NSI paper (clutter-filter design, maps)
  map      same depths, fine lateral sampling (default 20 um) for UPM maps
  profile  3 depth rows around the cross-section, very fine lateral sampling
           (default 2 um) for trace widths

The SVD clutter filter is a temporal projector computed on the paper grid and
applied to every field and grid (so S_dc1 = Z + cU is preserved after filtering).

Examples
  # GPU, MBTrace (WSL):
  python scripts/run_mbtrace.py --rf ~/data/Open-NSI/Basic/data/MBTrace.mat --out results/mbtrace
  # CPU smoke test on synthetic data:
  python scripts/make_synthetic.py --out results/synthetic/rf.npy
  python scripts/run_mbtrace.py --rf results/synthetic/rf.npy --cpu --preset synthetic --out results/synthetic
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.analysis import match, peak_widths_db, to_db  # noqa: E402
from angle_upm.beamform import Acquisition, beamform_fields  # noqa: E402
from angle_upm.core import svd_temporal_projector, upm_phase_sums, upm_rs_convention  # noqa: E402

PRESETS = {
    # Angle-NSI paper geometry for MBTrace
    "mbtrace": dict(x_range_mm=(-6.0, 6.0), z_range_mm=(1.0, 18.0), nx_paper=120, nz=170,
                    cross_depth_mm=11.0, svd_low=10, svd_high=349),
    # small grid for the synthetic smoke test
    "synthetic": dict(x_range_mm=(-2.0, 2.0), z_range_mm=(9.0, 13.0), nx_paper=40, nz=41,
                      cross_depth_mm=11.0, svd_low=1, svd_high=10_000),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rf", required=True, type=Path, help="MBTrace.mat / MBTrace.npy / synthetic .npy")
    p.add_argument("--out", type=Path, default=Path("results/mbtrace"))
    p.add_argument("--preset", choices=sorted(PRESETS), default="mbtrace")
    p.add_argument("--c-values", default="0.02,0.05,0.1,0.2,0.32")
    p.add_argument("--c-display", type=float, default=0.1)
    p.add_argument("--frame-rate", type=float, default=1000.0, help="compounded frame rate [Hz]")
    p.add_argument("--map-dx-um", type=float, default=20.0)
    p.add_argument("--profile-dx-um", type=float, default=2.0)
    p.add_argument("--svd-low", type=int, default=None)
    p.add_argument("--svd-high", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--block-voxels", type=int, default=8192)
    p.add_argument("--chunk-voxels", type=int, default=16384)
    p.add_argument("--grids", default="paper,map,profile")
    p.add_argument("--cpu", action="store_true", help="force NumPy (no CuPy)")
    p.add_argument("--device", type=int, default=0)
    return p.parse_args()


def load_rf(path: Path) -> np.ndarray:
    path = Path(path).expanduser()
    npy = path.with_suffix(".npy")
    if path.suffix == ".npy":
        rf = np.load(path, mmap_mode="r")
    elif npy.is_file():
        print(f"Using cached {npy}")
        rf = np.load(npy, mmap_mode="r")
    else:
        try:
            import scipy.io as sio
            rf = sio.loadmat(path)["RF"]
        except NotImplementedError:  # MAT v7.3
            import h5py
            with h5py.File(path, "r") as f:
                rf = np.array(f["RF"]).T
        np.save(npy, rf)
        rf = np.load(npy, mmap_mode="r")
    if rf.ndim == 3:
        rf = rf[:, :, :, None]
    return rf


def get_backend(force_cpu: bool, device: int):
    if force_cpu:
        return np, "numpy"
    try:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(device))
        import cupy as cp
        cp.zeros(1).sum()
        return cp, f"cupy {cp.__version__}"
    except Exception as exc:  # pragma: no cover - depends on the machine
        print(f"CuPy unavailable ({exc}); falling back to NumPy.")
        return np, "numpy"


def to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def filtered_products(fields, P, cs, xp, chunk, c_rs=None):
    """Apply the temporal projector and compute PD, Kasai phase and UPM maps in voxel chunks."""
    n_vox = fields["U"].shape[0]
    out = {"pd": np.zeros(n_vox), "phase": np.zeros(n_vox)}
    for dom in ("ang", "rx"):
        for c in cs:
            out[f"upm_{dom}_{c:g}"] = np.zeros(n_vox)
        if c_rs is not None:
            out[f"upmrs_{dom}_{c_rs:g}"] = np.zeros(n_vox)
    for a in range(0, n_vox, chunk):
        b = min(n_vox, a + chunk)
        U = xp.asarray(fields["U"][a:b]) @ P
        Za = xp.asarray(fields["Z_ang"][a:b]) @ P
        Zr = xp.asarray(fields["Z_rx"][a:b]) @ P
        r1 = (U[:, 1:] * xp.conj(U[:, :-1])).sum(1)
        out["pd"][a:b] = to_np((xp.abs(U) ** 2).sum(1))
        out["phase"][a:b] = to_np(xp.angle(r1))
        for c in cs:
            out[f"upm_ang_{c:g}"][a:b] = to_np(upm_phase_sums(U, Za, c)["UPM"])
            out[f"upm_rx_{c:g}"][a:b] = to_np(upm_phase_sums(U, Zr, c)["UPM"])
        if c_rs is not None:  # Research Square ordering, for comparison
            out[f"upmrs_ang_{c_rs:g}"][a:b] = to_np(upm_rs_convention(U, Za, c_rs))
            out[f"upmrs_rx_{c_rs:g}"][a:b] = to_np(upm_rs_convention(U, Zr, c_rs))
    return out


def main():
    args = parse_args()
    cfg = dict(PRESETS[args.preset])
    svd_low = args.svd_low if args.svd_low is not None else cfg["svd_low"]
    svd_high = args.svd_high if args.svd_high is not None else cfg["svd_high"]
    cs = [float(v) for v in args.c_values.split(",") if v.strip()]
    if args.c_display not in cs:
        cs.append(args.c_display)
    grids_wanted = [g.strip() for g in args.grids.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    xp, backend = get_backend(args.cpu, args.device)
    acq = Acquisition()
    t0 = time.perf_counter()

    rf = load_rf(args.rf)
    n_frames = rf.shape[3] if args.max_frames is None else min(rf.shape[3], args.max_frames)
    print(f"RF shape {rf.shape}; using {n_frames} frames; backend {backend}")

    x0, x1 = (v * 1e-3 for v in cfg["x_range_mm"])
    z = np.linspace(cfg["z_range_mm"][0] * 1e-3, cfg["z_range_mm"][1] * 1e-3, cfg["nz"])
    iz = int(np.argmin(np.abs(z * 1e3 - cfg["cross_depth_mm"])))
    grids = {
        "paper": (np.linspace(x0, x1, cfg["nx_paper"]), z),
        "map": (np.arange(x0, x1 + 1e-12, args.map_dx_um * 1e-6), z),
        "profile": (np.arange(x0, x1 + 1e-12, args.profile_dx_um * 1e-6), z[max(iz - 1, 0):iz + 2]),
    }
    fields, timings = {}, {}
    for name in ["paper"] + [g for g in grids_wanted if g != "paper"]:
        gx, gz = grids[name]
        print(f"Beamforming grid '{name}': {len(gx)} x {len(gz)} voxels")
        ts = time.perf_counter()
        fields[name] = beamform_fields(rf, gx, gz, acq, xp=xp, block_voxels=args.block_voxels,
                                       max_frames=n_frames)
        timings[f"beamform_{name}_s"] = time.perf_counter() - ts

    # Temporal SVD projector from the paper-grid DAS Casorati matrix
    ts = time.perf_counter()
    high = min(svd_high, n_frames)
    P = svd_temporal_projector(xp.asarray(fields["paper"]["U"]), svd_low, high)
    timings["svd_s"] = time.perf_counter() - ts

    results = {}
    for name in fields:
        ts = time.perf_counter()
        results[name] = filtered_products(fields[name], P, cs, xp, args.chunk_voxels, c_rs=args.c_display)
        timings[f"products_{name}_s"] = time.perf_counter() - ts

    # ---------------- metrics ----------------
    n_pairs = n_frames - 1
    summary = {"rf_shape": list(map(int, rf.shape)), "frames_used": int(n_frames), "backend": backend,
               "preset": args.preset, "svd": [svd_low, high], "c_values": cs,
               "frame_rate_hz": args.frame_rate, "cross_section_depth_mm": float(z[iz] * 1e3),
               "grids": {k: [len(v[0]), len(v[1])] for k, v in grids.items() if k in fields},
               "timings_s": timings, "methods": {}}

    mname = "map" if "map" in results else "paper"
    gx, gz = grids[mname]
    R = results[mname]
    pd_db = to_db(np.sqrt(R["pd"]))
    flow = pd_db > -20.0
    for dom in ("ang", "rx"):
        for c in cs:
            m = R[f"upm_{dom}_{c:g}"]
            sel = flow & (np.abs(m) > np.pi)
            agree = float(np.mean(np.sign(m[sel]) == -np.sign(R["phase"][sel]))) if sel.any() else None
            summary["methods"][f"{dom}_{c:g}"] = {
                "domain": "angle" if dom == "ang" else "receive", "c": c,
                "direction_agreement_with_cfi": agree,
                "flow_pixels_gated": int(sel.sum()), "flow_pixels": int(flow.sum()),
                "mean_abs_fraction_gated_in_flow": float(np.mean(np.abs(m[flow])) / (2 * np.pi * n_pairs))
                if flow.any() else None,
            }

    for dom in ("ang", "rx"):
        arx, rs = R[f"upm_{dom}_{args.c_display:g}"], R[f"upmrs_{dom}_{args.c_display:g}"]
        if flow.any():
            summary["methods"][f"{dom}_{args.c_display:g}"]["rs_convention_relative_difference"] = float(
                np.mean(np.abs(arx[flow] - rs[flow])) / max(np.mean(np.abs(arx[flow])), 1e-12))
            summary["methods"][f"{dom}_{args.c_display:g}"]["rs_convention_correlation"] = float(
                np.corrcoef(arx[flow], rs[flow])[0, 1]) if np.std(arx[flow]) > 0 and np.std(rs[flow]) > 0 else None

    if "profile" in results:
        px, pz = grids["profile"]
        Rp = results["profile"]
        nzp = len(pz)
        row = min(1, nzp - 1)
        def prof(key):
            return Rp[key].reshape(len(px), nzp)[:, row]
        x_mm = px * 1e3
        ref = peak_widths_db(x_mm, to_db(np.sqrt(prof("pd"))))
        summary["profile"] = {"depth_mm": float(pz[row] * 1e3),
                              "pd_peaks": [p.__dict__ for p in ref]}
        for dom in ("ang", "rx"):
            for c in cs:
                tgt = peak_widths_db(x_mm, to_db(prof(f"upm_{dom}_{c:g}")))
                pairs = match(ref, tgt, 0.15)
                widths = [tgt[j].width_mm for _, j in pairs]
                summary["methods"][f"{dom}_{c:g}"].update({
                    "profile_peaks": len(tgt), "matched_to_pd": len(pairs),
                    "matched_widths_mm": widths,
                    "mean_matched_width_mm": float(np.mean(widths)) if widths else None,
                })
        summary["profile"]["pd_mean_width_mm"] = float(np.mean([p.width_mm for p in ref])) if ref else None

    summary["timings_s"]["total_s"] = time.perf_counter() - t0
    np.savez_compressed(args.out / "arrays.npz",
                        **{f"{g}_x_mm": grids[g][0] * 1e3 for g in results},
                        **{f"{g}_z_mm": grids[g][1] * 1e3 for g in results},
                        **{f"{g}_{k}": v.reshape(len(grids[g][0]), len(grids[g][1]))
                           for g in results for k, v in results[g].items()},
                        n_pairs=n_pairs)
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    make_figures(args, grids, results, summary, cs, n_pairs)
    print(json.dumps({k: v for k, v in summary.items() if k in ("timings_s", "profile")}, indent=2))
    print(f"Outputs written to {args.out}")


def make_figures(args, grids, results, summary, cs, n_pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cd = args.c_display
    mname = "map" if "map" in results else "paper"
    gx, gz = grids[mname]
    R = results[mname]
    ext = [gx[0] * 1e3, gx[-1] * 1e3, gz[-1] * 1e3, gz[0] * 1e3]
    shape = (len(gx), len(gz))
    pd_db = to_db(np.sqrt(R["pd"])).reshape(shape).T
    vel = (1481.0 * args.frame_rate * R["phase"] / (4 * np.pi * 15.625e6)).reshape(shape).T * 1e3
    vel = np.where(pd_db > -25, vel, np.nan)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    im = ax[0].imshow(pd_db, extent=ext, cmap="hot", vmin=-35, vmax=0, aspect="auto")
    ax[0].set_title("Power Doppler (DAS) [dB]")
    fig.colorbar(im, ax=ax[0])
    vmax = np.nanpercentile(np.abs(vel), 99) if np.isfinite(vel).any() else 1
    im = ax[1].imshow(vel, extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax[1].set_title("Colour Doppler [mm/s], + toward probe")
    fig.colorbar(im, ax=ax[1])
    for k, (dom, lab) in enumerate((("rx", "Receive UPM"), ("ang", "Angle-UPM"))):
        m = R[f"upm_{dom}_{cd:g}"].reshape(shape).T / (2 * np.pi * n_pairs)
        lim = max(np.percentile(np.abs(m), 99.5), 1e-6)
        im = ax[2 + k].imshow(m, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax[2 + k].set_title(f"{lab}, c = {cd:g} [gated fraction]")
        fig.colorbar(im, ax=ax[2 + k])
    for a in ax:
        a.set_xlabel("x [mm]")
    ax[0].set_ylabel("z [mm]")
    fig.savefig(args.out / "fig_maps.png", dpi=150)
    plt.close(fig)

    if "profile" in results:
        px, pz = grids["profile"]
        Rp = results["profile"]
        row = min(1, len(pz) - 1)
        def prof(key):
            return Rp[key].reshape(len(px), len(pz))[:, row]
        x_mm = px * 1e3
        fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
        ax.plot(x_mm, to_db(np.sqrt(prof("pd"))), "k", lw=1.2, label="Power Doppler (DAS)")
        ax.plot(x_mm, to_db(prof(f"upm_rx_{cd:g}")), color="#1F4E79", lw=1, label=f"Receive UPM, c={cd:g}")
        ax.plot(x_mm, to_db(prof(f"upm_ang_{cd:g}")), color="#C0504D", lw=1, label=f"Angle-UPM, c={cd:g}")
        ax.set_ylim(-40, 2)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("normalized [dB]")
        ax.set_title(f"Lateral profiles at z = {pz[row] * 1e3:.2f} mm")
        ax.legend(loc="lower right")
        fig.savefig(args.out / "fig_profiles.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
        for dom, col, lab in (("rx", "#1F4E79", "Receive UPM"), ("ang", "#C0504D", "Angle-UPM")):
            w = [summary["methods"][f"{dom}_{c:g}"]["mean_matched_width_mm"] for c in cs]
            ax.plot(cs, [np.nan if v is None else v * 1e3 for v in w], "o-", color=col, label=lab)
        pdw = summary["profile"].get("pd_mean_width_mm")
        if pdw:
            ax.axhline(pdw * 1e3, color="k", ls="--", label="Power Doppler")
        ax.set_xscale("log")
        ax.set_xlabel("DC offset c")
        ax.set_ylabel("mean matched width [um]")
        ax.legend()
        fig.savefig(args.out / "fig_c_sweep.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
