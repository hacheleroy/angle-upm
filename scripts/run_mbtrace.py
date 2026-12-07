#!/usr/bin/env python3
"""Angle-UPM vs receive UPM vs colour Doppler on the Open-NSI MBTrace acquisition.

Beamforming mirrors angle_domain_NSI/src/doppler_mbtrace.py. Three grids are used:
  paper    120 x 170 grid of the Angle-NSI paper (clutter-filter design, maps)
  map      same depths, fine lateral sampling (default 20 um) for UPM maps
  profile  3 depth rows around the cross-section, very fine lateral sampling
           (default 2 um) for vessel widths

The SVD clutter filter is a temporal projector computed on the paper grid and
applied to every field and grid (so S_dc1 = Z + cU is preserved after filtering).
The map and profile grids are beamformed and reduced chunk by chunk, so their
Casorati matrices are never held in memory at once.

Comparing the two domains. The UPM gate width scales as c / sigma, where sigma
is the null slope of the split (sigma_theta for the angles, sigma_rx for the
receive half-apertures; see angle_upm.beamform.lever_arms). Equal c is therefore
not equal resolution: for every receive c the angle domain is also evaluated at
the matched value c * sigma_theta / sigma_rx, which gives the same gate width.

Metrics (summary.json)
  direction_agreement_with_cfi  sign(P_UPM) == -sign(Kasai phase) where gated
  flow_bg_ratio, signed_cnr, auc  flow (PD > -20 dB) vs background (PD < -35 dB)
  vessels                        per power-Doppler vessel on the profile row:
                                 UPM peak-to-background ratio and FWHM width
  matched_pairs                  receive c vs angle c with the same gate width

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
from angle_upm.analysis import detection_metrics, peak_widths_db, to_db, vessel_widths  # noqa: E402
from angle_upm.beamform import (Acquisition, beamform_fields, beamform_voxels,  # noqa: E402
                                grid_voxels, lever_arms)
from angle_upm.core import svd_temporal_projector, upm_phase_sums, upm_rs_convention  # noqa: E402

PRESETS = {
    # Angle-NSI paper geometry for MBTrace
    "mbtrace": dict(x_range_mm=(-6.0, 6.0), z_range_mm=(1.0, 18.0), nx_paper=120, nz=170,
                    cross_depth_mm=None, svd_low=10, svd_high=349),
    # small grid for the synthetic smoke test
    "synthetic": dict(x_range_mm=(-2.0, 2.0), z_range_mm=(9.0, 13.0), nx_paper=40, nz=41,
                      cross_depth_mm=11.0, svd_low=1, svd_high=10_000),
}
FLOW_DB, BACKGROUND_DB = -20.0, -35.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rf", required=True, type=Path, help="MBTrace.mat / MBTrace.npy / synthetic .npy")
    p.add_argument("--out", type=Path, default=Path("results/mbtrace"))
    p.add_argument("--preset", choices=sorted(PRESETS), default="mbtrace")
    p.add_argument("--c-values", default="0.02,0.05,0.1,0.2,0.32",
                   help="DC offsets evaluated in both domains (angle also gets the matched values)")
    p.add_argument("--no-matched", action="store_true", help="do not add the matched angle-domain c values")
    p.add_argument("--c-display", type=float, default=0.1)
    p.add_argument("--frame-rate", type=float, default=1000.0, help="compounded frame rate [Hz]")
    p.add_argument("--cross-depth-mm", type=float, default=None,
                   help="profile depth; default: preset value, else the paper-grid row with most flow")
    p.add_argument("--map-dx-um", type=float, default=20.0)
    p.add_argument("--profile-dx-um", type=float, default=2.0)
    p.add_argument("--svd-low", type=int, default=None)
    p.add_argument("--svd-high", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--block-voxels", type=int, default=32768, help="voxels per GPU beamforming block")
    p.add_argument("--chunk-voxels", type=int, default=65536, help="voxels beamformed and reduced at once")
    p.add_argument("--rf-on-gpu", choices=("auto", "yes", "no"), default="auto",
                   help="copy the RF frames to the GPU once (auto: if they fit in 40%% of free memory)")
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
    except Exception as exc:  # noqa: BLE001
        print(f"CuPy unavailable ({exc}); falling back to NumPy.")
        return np, "numpy"


def to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def rf_to_device(rf, n_t, xp, mode):
    """Copy the first n_t RF frames to the GPU as float32 when they fit (avoids one host copy per block)."""
    if xp is np or mode == "no":
        return rf, False
    need = int(np.prod(rf.shape[:3])) * n_t * 4
    free, _ = xp.cuda.runtime.memGetInfo()
    if mode == "auto" and need > 0.4 * free:
        print(f"RF kept in host memory ({need / 2**30:.1f} GB > 40% of free GPU memory)")
        return rf, False
    dev = xp.empty(tuple(rf.shape[:3]) + (n_t,), dtype=xp.float32)
    for t in range(n_t):
        dev[..., t] = xp.asarray(np.asarray(rf[..., t], dtype=np.float32))
    print(f"RF copied to the GPU ({need / 2**30:.1f} GB)")
    return dev, True


def method_keys(cs_ang, cs_rx):
    return [("ang", c) for c in cs_ang] + [("rx", c) for c in cs_rx]


def filtered_products(fields, P, keys, xp, chunk, c_rs=None):
    """Apply the temporal projector and compute PD, Kasai phase and UPM maps in voxel chunks."""
    n_vox = fields["U"].shape[0]
    out = {"pd": np.zeros(n_vox), "phase": np.zeros(n_vox)}
    for dom, c in keys:
        out[f"upm_{dom}_{c:g}"] = np.zeros(n_vox)
    if c_rs is not None:
        for dom in ("ang", "rx"):
            out[f"upmrs_{dom}_{c_rs:g}"] = np.zeros(n_vox)
    for a in range(0, n_vox, chunk):
        b = min(n_vox, a + chunk)
        U = xp.asarray(fields["U"][a:b]) @ P
        Z = {"ang": xp.asarray(fields["Z_ang"][a:b]) @ P, "rx": xp.asarray(fields["Z_rx"][a:b]) @ P}
        r1 = (U[:, 1:] * xp.conj(U[:, :-1])).sum(1)
        out["pd"][a:b] = to_np((xp.abs(U) ** 2).sum(1))
        out["phase"][a:b] = to_np(xp.angle(r1))
        for dom, c in keys:
            out[f"upm_{dom}_{c:g}"][a:b] = to_np(upm_phase_sums(U, Z[dom], c)["UPM"])
        if c_rs is not None:  # Research Square ordering, for comparison
            for dom in ("ang", "rx"):
                out[f"upmrs_{dom}_{c_rs:g}"][a:b] = to_np(upm_rs_convention(U, Z[dom], c_rs))
    return out


def stream_products(rf, x, z, acq, xp, P, keys, n_t, args, c_rs, name):
    """Beamform a grid chunk by chunk and keep only the reduced maps."""
    x_pix, z_pix = grid_voxels(x, z)
    n_vox = x_pix.size
    out, ts = None, time.perf_counter()
    for a in range(0, n_vox, args.chunk_voxels):
        b = min(n_vox, a + args.chunk_voxels)
        f = beamform_voxels(rf, x_pix[a:b], z_pix[a:b], acq, xp=xp, block_voxels=args.block_voxels,
                            max_frames=n_t, verbose=False)
        r = filtered_products(f, P, keys, xp, args.chunk_voxels, c_rs=c_rs)
        if out is None:
            out = {k: np.zeros(n_vox) for k in r}
        for k, v in r.items():
            out[k][a:b] = v
        print(f"  {name}: voxels {b}/{n_vox}  ({time.perf_counter() - ts:.1f} s)", flush=True)
    return out


def choose_depth(pd, gx, gz, z_lim_mm=(2.0, 16.0)):
    """Paper-grid depth row with the most flow pixels (PD > FLOW_DB)."""
    pd_db = to_db(np.sqrt(pd)).reshape(len(gx), len(gz))
    counts = (pd_db > FLOW_DB).sum(axis=0).astype(float)
    zmm = gz * 1e3
    counts[(zmm < z_lim_mm[0]) | (zmm > z_lim_mm[1])] = -1
    return int(np.argmax(counts))


def main():
    args = parse_args()
    cfg = dict(PRESETS[args.preset])
    svd_low = args.svd_low if args.svd_low is not None else cfg["svd_low"]
    svd_high = args.svd_high if args.svd_high is not None else cfg["svd_high"]
    cs = [float(v) for v in args.c_values.split(",") if v.strip()]
    grids_wanted = [g.strip() for g in args.grids.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    xp, backend = get_backend(args.cpu, args.device)
    acq = Acquisition()
    t0 = time.perf_counter()

    rf = load_rf(args.rf)
    n_frames = rf.shape[3] if args.max_frames is None else min(rf.shape[3], args.max_frames)
    rf_shape = list(map(int, rf.shape))
    print(f"RF shape {rf.shape}; using {n_frames} frames; backend {backend}")
    rf, on_gpu = rf_to_device(rf, n_frames, xp, args.rf_on_gpu)

    x0, x1 = (v * 1e-3 for v in cfg["x_range_mm"])
    z = np.linspace(cfg["z_range_mm"][0] * 1e-3, cfg["z_range_mm"][1] * 1e-3, cfg["nz"])
    gx_paper = np.linspace(x0, x1, cfg["nx_paper"])

    # gate-width matching between domains
    z_mid = float(np.clip(10e-3, z[0], z[-1]))
    sig_th, sig_rx = lever_arms(acq, z_mid)
    ratio = sig_th / sig_rx
    cs_rx = sorted(set(cs + [args.c_display]))
    cs_ang = sorted(set(cs_rx + ([] if args.no_matched else [round(c * ratio, 4) for c in cs_rx])))
    keys = method_keys(cs_ang, cs_rx)
    sigma = {"ang": sig_th, "rx": sig_rx}
    print(f"sigma_theta = {sig_th:.4f}, sigma_rx = {sig_rx:.4f}: angle c matching receive c = c x {ratio:.3f}")

    # paper grid: clutter filter design + maps
    timings = {}
    print(f"Beamforming grid 'paper': {len(gx_paper)} x {len(z)} voxels")
    ts = time.perf_counter()
    fields_paper = beamform_fields(rf, gx_paper, z, acq, xp=xp, block_voxels=args.block_voxels,
                                   max_frames=n_frames)
    timings["beamform_paper_s"] = time.perf_counter() - ts
    ts = time.perf_counter()
    high = min(svd_high, n_frames)
    P = svd_temporal_projector(xp.asarray(fields_paper["U"]), svd_low, high)
    timings["svd_s"] = time.perf_counter() - ts
    ts = time.perf_counter()
    results = {"paper": filtered_products(fields_paper, P, keys, xp, args.chunk_voxels, c_rs=args.c_display)}
    timings["products_paper_s"] = time.perf_counter() - ts
    del fields_paper

    depth_mm = args.cross_depth_mm if args.cross_depth_mm is not None else cfg["cross_depth_mm"]
    if depth_mm is None:
        iz = choose_depth(results["paper"]["pd"], gx_paper, z)
        depth_choice = "auto (paper-grid row with most flow pixels)"
    else:
        iz = int(np.argmin(np.abs(z * 1e3 - depth_mm)))
        depth_choice = "user/preset"
    grids = {
        "paper": (gx_paper, z),
        "map": (np.arange(x0, x1 + 1e-12, args.map_dx_um * 1e-6), z),
        "profile": (np.arange(x0, x1 + 1e-12, args.profile_dx_um * 1e-6), z[max(iz - 1, 0):iz + 2]),
    }
    for name in [g for g in grids_wanted if g in ("map", "profile")]:
        gx, gz = grids[name]
        print(f"Beamforming grid '{name}': {len(gx)} x {len(gz)} voxels")
        ts = time.perf_counter()
        results[name] = stream_products(rf, gx, gz, acq, xp, P, keys, n_frames, args, args.c_display, name)
        timings[f"{name}_s"] = time.perf_counter() - ts

    # ---------------- metrics ----------------
    n_pairs = n_frames - 1
    summary = {"rf_shape": rf_shape, "frames_used": int(n_frames), "backend": backend,
               "rf_on_gpu": on_gpu, "preset": args.preset, "svd": [svd_low, high],
               "c_values_receive": cs_rx, "c_values_angle": cs_ang,
               "sigma_theta": sig_th, "sigma_rx": sig_rx, "angle_c_per_receive_c": ratio,
               "frame_rate_hz": args.frame_rate, "cross_section_depth_mm": float(z[iz] * 1e3),
               "cross_section_depth_choice": depth_choice,
               "flow_mask": f"PD > {FLOW_DB:g} dB", "background_mask": f"PD < {BACKGROUND_DB:g} dB",
               "grids": {k: [len(v[0]), len(v[1])] for k, v in grids.items() if k in results},
               "timings_s": timings, "methods": {}}

    mname = "map" if "map" in results else "paper"
    R = results[mname]
    pd_db = to_db(np.sqrt(R["pd"]))
    flow = pd_db > FLOW_DB
    summary["metrics_grid"] = mname
    for dom, c in keys:
        m = R[f"upm_{dom}_{c:g}"]
        sel = flow & (np.abs(m) > np.pi)
        agree = float(np.mean(np.sign(m[sel]) == -np.sign(R["phase"][sel]))) if sel.any() else None
        entry = {"domain": "angle" if dom == "ang" else "receive", "c": c,
                 "c_over_sigma": c / sigma[dom], "same_gate_as_receive_c": c * sig_rx / sigma[dom],
                 "direction_agreement_with_cfi": agree,
                 "flow_pixels_gated": int(sel.sum()), "flow_pixels": int(flow.sum()),
                 "mean_abs_fraction_gated_in_flow":
                     float(np.mean(np.abs(m[flow])) / (2 * np.pi * n_pairs)) if flow.any() else None}
        entry.update(detection_metrics(m, pd_db, R["phase"], FLOW_DB, BACKGROUND_DB))
        summary["methods"][f"{dom}_{c:g}"] = entry

    for dom in ("ang", "rx"):
        arx, rs = R[f"upm_{dom}_{args.c_display:g}"], R[f"upmrs_{dom}_{args.c_display:g}"]
        if flow.any():
            e = summary["methods"][f"{dom}_{args.c_display:g}"]
            e["rs_convention_relative_difference"] = float(
                np.mean(np.abs(arx[flow] - rs[flow])) / max(np.mean(np.abs(arx[flow])), 1e-12))
            e["rs_convention_correlation"] = float(np.corrcoef(arx[flow], rs[flow])[0, 1]) \
                if np.std(arx[flow]) > 0 and np.std(rs[flow]) > 0 else None

    if "profile" in results:
        px, pz = grids["profile"]
        Rp = results["profile"]
        x_mm = px * 1e3

        def prof(key):  # mean over the 3 depth rows
            return Rp[key].reshape(len(px), len(pz)).mean(axis=1)

        pd_prof = prof("pd")
        ref = peak_widths_db(x_mm, to_db(np.sqrt(pd_prof)))
        ph_prof, w = prof("phase"), pd_prof
        signs = []
        for p in ref:  # expected UPM sign of each vessel: -sign of its PD-weighted Kasai phase
            win = np.abs(x_mm - p.x_mm) <= 0.3
            signs.append(-np.sign(np.sum(w[win] * np.exp(1j * ph_prof[win])).imag) or 1.0)
        summary["profile"] = {"depth_mm": float(z[iz] * 1e3), "rows_mm": (pz * 1e3).tolist(),
                              "pd_peaks": [p.__dict__ for p in ref],
                              "pd_mean_width_mm": float(np.mean([p.width_mm for p in ref])) if ref else None}
        for dom, c in keys:
            rows = vessel_widths(x_mm, prof(f"upm_{dom}_{c:g}"), ref, signs=signs)
            widths = [r["width_mm"] for r in rows if r["width_mm"] is not None]
            summary["methods"][f"{dom}_{c:g}"].update({
                "vessels": rows, "vessels_resolved": int(sum(r["resolved"] for r in rows)),
                "mean_resolved_width_mm": float(np.mean(widths)) if widths else None})

    summary["matched_pairs"] = []
    for c in cs_rx:
        ca = round(c * ratio, 4)
        if f"ang_{ca:g}" not in summary["methods"]:
            continue
        pick = ("flow_bg_ratio", "signed_cnr", "auc", "direction_agreement_with_cfi",
                "vessels_resolved", "mean_resolved_width_mm")
        summary["matched_pairs"].append({
            "receive_c": c, "angle_c": ca,
            "receive": {k: summary["methods"][f"rx_{c:g}"].get(k) for k in pick},
            "angle": {k: summary["methods"][f"ang_{ca:g}"].get(k) for k in pick}})

    summary["timings_s"]["total_s"] = time.perf_counter() - t0
    np.savez_compressed(args.out / "arrays.npz",
                        **{f"{g}_x_mm": grids[g][0] * 1e3 for g in results},
                        **{f"{g}_z_mm": grids[g][1] * 1e3 for g in results},
                        **{f"{g}_{k}": v.reshape(len(grids[g][0]), len(grids[g][1])).astype(np.float32)
                           for g in results for k, v in results[g].items()},
                        n_pairs=n_pairs, sigma_theta=sig_th, sigma_rx=sig_rx)
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    make_figures(args, grids, results, summary, cs_rx, ratio, n_pairs)
    print_table(summary)
    print(f"Total {summary['timings_s']['total_s']:.0f} s. Outputs written to {args.out}")


def print_table(summary):
    print(f"\nMatched gate widths (angle c = receive c x {summary['angle_c_per_receive_c']:.3f}), "
          f"metrics on the '{summary['metrics_grid']}' grid:")
    print(f"{'rx c':>6} {'ang c':>7} | {'flow/bg rx':>10} {'ang':>6} | {'CNR rx':>7} {'ang':>6} | "
          f"{'AUC rx':>6} {'ang':>5} | {'vessels rx':>10} {'ang':>4}")
    for p in summary["matched_pairs"]:
        r, a = p["receive"], p["angle"]

        def f(v, n=2):
            return "  -" if v is None else f"{v:.{n}f}"
        print(f"{p['receive_c']:>6g} {p['angle_c']:>7g} | {f(r['flow_bg_ratio']):>10} {f(a['flow_bg_ratio']):>6} | "
              f"{f(r['signed_cnr']):>7} {f(a['signed_cnr']):>6} | {f(r['auc'], 3):>6} {f(a['auc'], 3):>5} | "
              f"{str(r.get('vessels_resolved', '-')):>10} {str(a.get('vessels_resolved', '-')):>4}")


def make_figures(args, grids, results, summary, cs_rx, ratio, n_pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cd, c_hi = args.c_display, max(cs_rx)
    c_hi_ang = round(c_hi * ratio, 4)
    mname = summary["metrics_grid"]
    gx, gz = grids[mname]
    R = results[mname]
    ext = [gx[0] * 1e3, gx[-1] * 1e3, gz[-1] * 1e3, gz[0] * 1e3]
    shape = (len(gx), len(gz))
    pd_db = to_db(np.sqrt(R["pd"])).reshape(shape).T
    vel = (1481.0 * args.frame_rate * R["phase"] / (4 * np.pi * 15.625e6)).reshape(shape).T * 1e3
    vel = np.where(pd_db > -25, vel, np.nan)

    panels = [("rx", cd, f"Receive UPM, c = {cd:g}"), ("ang", cd, f"Angle-UPM, c = {cd:g} (same c)"),
              ("rx", c_hi, f"Receive UPM, c = {c_hi:g}"),
              ("ang", c_hi_ang, f"Angle-UPM, c = {c_hi_ang:g} (same gate width)")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5), constrained_layout=True)
    im = ax[0, 0].imshow(pd_db, extent=ext, cmap="hot", vmin=-35, vmax=0, aspect="auto")
    ax[0, 0].set_title("Power Doppler (DAS) [dB]")
    fig.colorbar(im, ax=ax[0, 0])
    vmax = np.nanpercentile(np.abs(vel), 99) if np.isfinite(vel).any() else 1
    im = ax[1, 0].imshow(vel, extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax[1, 0].set_title("Colour Doppler [mm/s], + toward probe")
    fig.colorbar(im, ax=ax[1, 0])
    for a, (dom, c, title) in zip((ax[0, 1], ax[0, 2], ax[1, 1], ax[1, 2]), panels):
        key = f"upm_{dom}_{c:g}"
        if key not in R:
            a.axis("off")
            continue
        m = R[key].reshape(shape).T / (2 * np.pi * n_pairs)
        lim = max(np.percentile(np.abs(m), 99.5), 1e-6)
        im = a.imshow(m, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        a.set_title(title + " [gated fraction]")
        fig.colorbar(im, ax=a)
    for a in ax.ravel():
        a.set_xlabel("x [mm]")
        a.set_ylabel("z [mm]")
    fig.savefig(args.out / "fig_maps.png", dpi=150)
    plt.close(fig)

    if "profile" in results:
        px, pz = grids["profile"]
        Rp = results["profile"]

        def prof(key):
            return Rp[key].reshape(len(px), len(pz)).mean(axis=1)
        x_mm = px * 1e3
        fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, constrained_layout=True)
        ax[0].plot(x_mm, to_db(np.sqrt(prof("pd"))), "k", lw=1.2)
        ax[0].set_ylim(-40, 2)
        ax[0].set_ylabel("Power Doppler [dB]")
        ax[0].set_title(f"Lateral profiles, mean of 3 rows at z = {summary['profile']['depth_mm']:.2f} mm")
        for dom, c, col, lab in (("rx", c_hi, "#1F4E79", f"Receive UPM, c={c_hi:g}"),
                                 ("ang", c_hi_ang, "#C0504D", f"Angle-UPM, c={c_hi_ang:g} (same gate)"),
                                 ("ang", c_hi, "#E3A08F", f"Angle-UPM, c={c_hi:g} (same c)")):
            key = f"upm_{dom}_{c:g}"
            if key in Rp:
                ax[1].plot(x_mm, prof(key) / (2 * np.pi * n_pairs), color=col, lw=0.8, label=lab)
        for p in summary["profile"]["pd_peaks"]:
            for a in ax:
                a.axvspan(p["x_mm"] - 0.3, p["x_mm"] + 0.3, color="0.9", zorder=0)
        ax[1].set_ylabel("UPM [gated fraction]")
        ax[1].set_xlabel("x [mm]")
        ax[1].legend(loc="upper right", fontsize=8)
        fig.savefig(args.out / "fig_profiles.png", dpi=150)
        plt.close(fig)

    meth = summary["methods"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for dom, col, lab in (("rx", "#1F4E79", "Receive UPM"), ("ang", "#C0504D", "Angle-UPM")):
        ent = sorted((e for e in meth.values() if e["domain"] == ("receive" if dom == "rx" else "angle")),
                     key=lambda e: e["c_over_sigma"])
        xs = [e["c_over_sigma"] for e in ent]
        for a, k in zip(ax, ("signed_cnr", "auc", "mean_resolved_width_mm")):
            ys = [np.nan if e.get(k) is None else e[k] * (1e3 if k.endswith("_mm") else 1) for e in ent]
            a.plot(xs, ys, "o-", color=col, label=lab)
    pdw = summary.get("profile", {}).get("pd_mean_width_mm")
    if pdw:
        ax[2].axhline(pdw * 1e3, color="k", ls="--", label="Power Doppler")
    for a, lab in zip(ax, ("signed CNR (flow vs background)", "AUC of |UPM|", "mean resolved width [um]")):
        a.set_xscale("log")
        a.set_xlabel("c / sigma  (equal value = equal gate width)")
        a.set_ylabel(lab)
        a.legend(fontsize=8)
    fig.savefig(args.out / "fig_c_sweep.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
