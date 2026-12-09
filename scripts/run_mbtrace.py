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

Phase calibration. An antisymmetric phase error between the two halves of a
split (left vs right steering angles, or left vs right receive half-apertures)
moves that domain's null sideways by -delta/slope. delta is estimated from the
data as the phase of sum_t B_R B_L^* (B_R, B_L: right and left group sums, from
U, Z and the 0-degree image B0), smoothed over a Gaussian window (default 1 mm)
so that the geometric part of the phase cancels over each point-spread function.
The corrected angle domain is reported as 'angcal' (the receive estimate is a
diagnostic only: it is biased by tens of um in synthetic tests).

Metrics (summary.json)
  direction_agreement_with_cfi  sign(P_UPM) == -sign(Kasai phase) where gated
  flow_bg_ratio, signed_cnr, auc  flow (PD > -20 dB) vs background (PD < -35 dB)
  vessels                        per power-Doppler vessel on the profile row:
                                 UPM peak-to-background ratio and FWHM width
  matched_pairs                  receive c vs angle c with the same gate width
  track_offsets                  lateral offset of each UPM track from the PD peak
  calibration                    estimated null shifts (um) per lateral band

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
from angle_upm.analysis import (detection_metrics, peak_widths_db, to_db,  # noqa: E402
                                track_offsets, vessel_widths)
from angle_upm.beamform import (Acquisition, beamform_fields, beamform_voxels,  # noqa: E402
                                grid_voxels, lever_arms)
from angle_upm.zea_io import is_zea_subset, load_zea_subset  # noqa: E402
from angle_upm.core import (lr_correlation, phase_balance, sign_weights, svd_temporal_projector,  # noqa: E402
                            upm_phase_sums, upm_rs_convention)

PRESETS = {
    # Angle-NSI paper geometry for MBTrace
    "mbtrace": dict(x_range_mm=(-6.0, 6.0), z_range_mm=(1.0, 18.0), nx_paper=120, nz=170,
                    cross_depth_mm=None, svd_low=10, svd_high=349),
    # small grid for the synthetic smoke test
    "synthetic": dict(x_range_mm=(-2.0, 2.0), z_range_mm=(9.0, 13.0), nx_paper=40, nz=41,
                      cross_depth_mm=11.0, svd_low=1, svd_high=10_000),
    # Open-H-RF subsets: lateral range from the probe aperture, grid from --paper-dx-um (set in main)
    "zea": dict(x_range_mm=None, z_range_mm=(1.0, 12.0), nx_paper=None, nz=None,
                cross_depth_mm=None, svd_low=None, svd_high=10_000),
}
FLOW_DB, BACKGROUND_DB = -20.0, -35.0
# P_UPM as defined in Kou et al. (arXiv Methods) is positive for flow AWAY from the probe
# (Kasai phase < 0). Figures show -P_UPM so that, as in the colour Doppler panel, red = toward
# the probe. arrays.npz and all metrics keep the original P_UPM sign.
UPM_DISPLAY_SIGN = -1.0
DOMAIN_LABEL = {"ang": "angle", "rx": "receive", "angcal": "angle, calibrated", "rxcal": "receive, calibrated"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rf", required=True, type=Path, help="MBTrace.mat / MBTrace.npy / synthetic .npy")
    p.add_argument("--out", type=Path, default=Path("results/mbtrace"))
    p.add_argument("--preset", choices=["auto"] + sorted(PRESETS), default="auto",
                   help="grid preset; auto = mbtrace for .mat/.npy, zea for Open-H-RF subsets")
    p.add_argument("--x-range-mm", type=float, nargs=2, default=None, help="override the lateral range")
    p.add_argument("--z-range-mm", type=float, nargs=2, default=None, help="override the depth range")
    p.add_argument("--paper-dx-um", type=float, default=100.0, help="paper-grid spacing when ranges are set")
    p.add_argument("--f-number", type=float, default=1.0)
    p.add_argument("--iq-conj", choices=("auto", "yes", "no"), default="auto",
                   help="IQ data: conjugate the samples (auto: pick the convention that focuses)")
    p.add_argument("--q-delay", choices=("auto", "on", "off"), default="auto",
                   help="IQ data: correct the quarter-period I/Q sampling offset (auto: ULMShare files)")
    p.add_argument("--c-values", default="0.02,0.05,0.1,0.2,0.32",
                   help="DC offsets evaluated in both domains (angle also gets the matched values)")
    p.add_argument("--no-matched", action="store_true", help="do not add the matched angle-domain c values")
    p.add_argument("--c-display", type=float, default=0.1)
    p.add_argument("--frame-rate", type=float, default=None,
                   help="compounded frame rate [Hz] (default: from the file, else 1000)")
    p.add_argument("--no-calibration", action="store_true", help="skip the left/right phase calibration")
    p.add_argument("--cal-sigma-mm", type=float, default=1.0, help="Gaussian window of the calibration [mm]")
    p.add_argument("--cross-depth-mm", type=float, default=None,
                   help="profile depth; default: preset value, else the paper-grid row with most flow")
    p.add_argument("--map-dx-um", type=float, default=20.0)
    p.add_argument("--profile-dx-um", type=float, default=2.0)
    p.add_argument("--svd-low", type=int, default=None)
    p.add_argument("--svd-high", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--block-frames", type=int, default=None,
                   help="process frames in blocks of this size (acquisition buffers), each with its own "
                        "SVD filter; UPM, power and Kasai sums are added over blocks (default: one block)")
    p.add_argument('--accumulation-frames', default='',
                   help='Save prefix PD, complex lag-one and UPM sums at these block-end frame counts.')
    p.add_argument('--calibration-frames', type=int, default=None,
                   help='Estimate phase calibration from this initial block-aligned prefix only.')
    p.add_argument("--angles", default=None,
                   help="keep only transmits with these |angles| in degrees, e.g. '0,11' (symmetric pairs)")
    p.add_argument("--block-voxels", type=int, default=32768, help="voxels per GPU beamforming block")
    p.add_argument("--chunk-voxels", type=int, default=65536, help="voxels beamformed and reduced at once")
    p.add_argument("--rf-on-gpu", choices=("auto", "yes", "no"), default="auto",
                   help="copy the RF frames to the GPU once (auto: if they fit in 40%% of free memory)")
    p.add_argument("--grids", default="paper,map,profile")
    p.add_argument("--cpu", action="store_true", help="force NumPy (no CuPy)")
    p.add_argument('--require-gpu', action='store_true', help='Stop if a working CuPy backend is unavailable.')
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    args.accumulation_stops = sorted(set(int(v) for v in args.accumulation_frames.split(',') if v.strip()))
    return args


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
    dt = np.complex64 if np.iscomplexobj(rf) else np.float32
    need = int(np.prod(rf.shape[:3])) * n_t * np.dtype(dt).itemsize
    free, _ = xp.cuda.runtime.memGetInfo()
    if mode == "auto" and need > 0.4 * free:
        print(f"RF kept in host memory ({need / 2**30:.1f} GB > 40% of free GPU memory)")
        return rf, False
    dev = xp.empty(tuple(rf.shape[:3]) + (n_t,), dtype=dt)
    for t in range(n_t):
        dev[..., t] = xp.asarray(np.asarray(rf[..., t], dtype=dt))
    print(f"RF copied to the GPU ({need / 2**30:.1f} GB)")
    return dev, True


def method_keys(cs_ang, cs_rx, calibrate):
    doms = ("ang", "rx", "angcal") if calibrate else ("ang", "rx")
    return [(d, c) for d in doms for c in (cs_ang if d.startswith("ang") else cs_rx)]


def smooth_complex(R, gx, gz, sigma_mm):
    """Gaussian smoothing (sigma_mm) of a complex map R (nx, nz) sampled on gx, gz [m]."""
    from scipy.ndimage import gaussian_filter
    sig = (sigma_mm * 1e-3 / float(np.median(np.diff(gx))), sigma_mm * 1e-3 / float(np.median(np.diff(gz))))
    return gaussian_filter(R.real, sig, mode="nearest") + 1j * gaussian_filter(R.imag, sig, mode="nearest")


def complex_interpolator(S, gx, gz):
    """Bilinear interpolation of the complex map S (nx, nz) at arbitrary voxels (x, z) [m]."""
    from scipy.interpolate import RegularGridInterpolator
    fr = RegularGridInterpolator((gx, gz), S.real, bounds_error=False, fill_value=None)
    fi = RegularGridInterpolator((gx, gz), S.imag, bounds_error=False, fill_value=None)

    def at(x, z):
        pts = np.stack([np.asarray(x, float), np.asarray(z, float)], axis=1)
        return fr(pts) + 1j * fi(pts)
    return at


def filtered_products(fields, P, keys, xp, chunk, c_rs=None, cal=None):
    """Apply the temporal projector and compute PD, Kasai phase and UPM maps in voxel chunks.

    cal: optional dict {"ang": phasor} and/or {"rx": phasor} (one complex value per
    voxel) giving the right-minus-left phase to remove for the 'angcal' / 'rxcal' domains.
    """
    n_vox = fields["U"].shape[0]
    out = {"pd": np.zeros(n_vox), "r1": np.zeros(n_vox, complex)}
    for dom, c in keys:
        out[f"upm_{dom}_{c:g}"] = np.zeros(n_vox)
    if c_rs is not None:
        for dom in ("ang", "rx"):
            out[f"upmrs_{dom}_{c_rs:g}"] = np.zeros(n_vox)
    for a in range(0, n_vox, chunk):
        b = min(n_vox, a + chunk)
        U = xp.asarray(fields["U"][a:b]) @ P
        Z = {"ang": xp.asarray(fields["Z_ang"][a:b]) @ P, "rx": xp.asarray(fields["Z_rx"][a:b]) @ P}
        Uk = {"ang": U, "rx": U}
        if cal is not None and "ang" in cal:
            B0 = xp.asarray(fields["B0"][a:b]) @ P
            Uk["angcal"], Z["angcal"] = phase_balance(U, Z["ang"], B0, xp.asarray(cal["ang"][a:b]))
        if cal is not None and "rx" in cal:
            Uk["rxcal"], Z["rxcal"] = phase_balance(U, Z["rx"], None, xp.asarray(cal["rx"][a:b]))
        r1 = (U[:, 1:] * xp.conj(U[:, :-1])).sum(1)
        out["pd"][a:b] = to_np((xp.abs(U) ** 2).sum(1))
        out["r1"][a:b] = to_np(r1)
        for dom, c in keys:
            out[f"upm_{dom}_{c:g}"][a:b] = to_np(upm_phase_sums(Uk[dom], Z[dom], c)["UPM"])
        if c_rs is not None:  # Research Square ordering, for comparison
            for dom in ("ang", "rx"):
                out[f"upmrs_{dom}_{c_rs:g}"][a:b] = to_np(upm_rs_convention(U, Z[dom], c_rs))
    return out


def make_blocks(n_frames, block):
    """Consecutive frame blocks (acquisition buffers); a short tail block is dropped."""
    if not block or block >= n_frames:
        return [(0, n_frames)]
    bl = [(a, min(a + block, n_frames)) for a in range(0, n_frames, block)]
    if len(bl) > 1 and bl[-1][1] - bl[-1][0] < max(8, block // 2):
        bl = bl[:-1]
    return bl


def accumulate(dst, src, sl=slice(None)):
    for k, v in src.items():
        dst[k][sl] += v


def finalize(res):
    """Sums over blocks -> maps: Kasai phase from the summed lag-one autocorrelation."""
    out = {k: v for k, v in res.items() if k != "r1"}
    out["phase"] = np.angle(res["r1"])
    return out


def save_accumulation(args, name, count, values, x, z, blocks):
    """Retain additive sufficient statistics for exact temporal accumulation."""
    pairs = sum(last-first-1 for first,last in blocks if last <= count)
    path = args.out / f'accumulation_{name}_{count:05d}.npz'
    np.savez_compressed(path, x_mm=np.asarray(x)*1e3, z_mm=np.asarray(z)*1e3,
                        frames=count, n_pairs=pairs,
                        **{key:value.reshape(len(x),len(z)) for key,value in values.items()})


def stream_products(rf, x, z, acq, xp, Ps, blocks, keys, args, c_rs, name, cal_at=None):
    """Beamform a grid chunk by chunk (and block by block) and keep only the summed maps.

    Ps: one temporal projector per frame block. cal_at: optional dict {"ang": f},
    f(x, z) -> calibration phasors.
    """
    x_pix, z_pix = grid_voxels(x, z)
    n_vox = x_pix.size
    out, ts = None, time.perf_counter()
    checkpoints = {}
    for a in range(0, n_vox, args.chunk_voxels):
        b = min(n_vox, a + args.chunk_voxels)
        cal = None if cal_at is None else {d: fn(x_pix[a:b], z_pix[a:b]) for d, fn in cal_at.items()}
        for (f0, f1), P in zip(blocks, Ps):
            f = beamform_voxels(rf[..., f0:f1], x_pix[a:b], z_pix[a:b], acq, xp=xp,
                                block_voxels=args.block_voxels, verbose=False)
            r = filtered_products(f, P, keys, xp, args.chunk_voxels, c_rs=c_rs, cal=cal)
            if out is None:
                out = {k: np.zeros(n_vox, dtype=v.dtype) for k, v in r.items()}
            accumulate(out, r, slice(a, b))
            if f1 in args.accumulation_stops:
                if f1 not in checkpoints:
                    checkpoints[f1] = {key:np.zeros_like(value) for key,value in out.items()}
                for key in out:
                    checkpoints[f1][key][a:b] = out[key][a:b]
        print(f"  {name}: voxels {b}/{n_vox}  ({time.perf_counter() - ts:.1f} s)", flush=True)
    for count, values in checkpoints.items():
        save_accumulation(args,name,count,values,x,z,blocks)
    return finalize(out)


def choose_depth(pd, gx, gz, z_lim_mm=(2.0, 16.0)):
    """Paper-grid depth row with the most flow pixels (PD > FLOW_DB)."""
    pd_db = to_db(np.sqrt(pd)).reshape(len(gx), len(gz))
    counts = (pd_db > FLOW_DB).sum(axis=0).astype(float)
    zmm = gz * 1e3
    counts[(zmm < z_lim_mm[0]) | (zmm > z_lim_mm[1])] = -1
    return int(np.argmax(counts))


def select_angles(rf, acq, spec, n_frames):
    """Keep the transmits whose |angle| is in spec ('0,2.8,11', degrees, +-0.15 deg); firing order kept."""
    keep = [float(v) for v in spec.split(",") if v.strip()]
    ang = np.asarray(acq.angles_deg, dtype=float)
    idx = [k for k, a in enumerate(ang) if any(abs(abs(a) - v) < 0.15 for v in keep)]
    if not idx:
        raise ValueError(f"No transmit matches --angles {spec}; available {ang.tolist()}")
    rf = np.ascontiguousarray(np.asarray(rf[..., :n_frames])[:, :, idx, :])
    acq.angles_deg = ang[idx]
    for name in ("t0_delays", "tx_apodizations", "initial_times"):
        v = getattr(acq, name)
        if v is not None:
            setattr(acq, name, np.asarray(v)[idx])
    sign_weights(acq.angles_deg)   # raises if the subset is not made of symmetric pairs
    return rf, acq


def focus_energy(rf, acq, xp, gx, gz, n_frames=4):
    """Mean |U|^2 of a few uncompounded-clutter frames on a coarse grid (focusing check)."""
    f = beamform_fields(rf, gx, gz, acq, xp=xp, block_voxels=65536, max_frames=n_frames, verbose=False)
    return float(np.mean(np.abs(f["U"]) ** 2))


def main():
    args = parse_args()
    cs = [float(v) for v in args.c_values.split(",") if v.strip()]
    grids_wanted = [g.strip() for g in args.grids.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    xp, backend = get_backend(args.cpu, args.device)
    if args.require_gpu and xp is np:
        raise RuntimeError('This run requires a working CuPy GPU backend.')
    t0 = time.perf_counter()

    meta = {}
    if is_zea_subset(args.rf):
        rf, acq, meta = load_zea_subset(args.rf, args.max_frames, q_delay=args.q_delay, f_number=args.f_number)
        preset = "zea" if args.preset == "auto" else args.preset
        print(f"Open-H-RF subset {meta['source']} (first frame {meta['first_frame']}): "
              f"{'IQ' if acq.iq else 'RF'}, fc {acq.fc / 1e6:.3f} MHz, fs {acq.fs / 1e6:.3f} MHz, "
              f"up-sampling x{acq.upsample}, Q-delay correction {'on' if acq.q_delay_s else 'off'}, "
              f"angles (firing order) {np.round(acq.angles_deg, 2).tolist()}")
    else:
        rf, acq = load_rf(args.rf), Acquisition(f_number=args.f_number)
        preset = "mbtrace" if args.preset == "auto" else args.preset
    cfg = dict(PRESETS[preset])
    n_frames = rf.shape[3] if args.max_frames is None else min(rf.shape[3], args.max_frames)
    if preset == "zea":
        half = np.floor(2 * (meta["aperture_mm"] / 2 - 0.5)) / 2
        cfg["x_range_mm"] = (-half, half)
        d0, d1 = meta["depth_range_mm"]
        cfg["z_range_mm"] = (round(d0 + 0.3, 1), round(min(d1, d0 + 9.3), 1))
        cfg["svd_low"] = max(5, int(round(0.025 * n_frames)))
    if args.x_range_mm:
        cfg["x_range_mm"] = tuple(args.x_range_mm)
    if args.z_range_mm:
        cfg["z_range_mm"] = tuple(args.z_range_mm)
    if preset == "zea" or args.x_range_mm or args.z_range_mm:
        dx = args.paper_dx_um * 1e-3
        cfg["nx_paper"] = int(round((cfg["x_range_mm"][1] - cfg["x_range_mm"][0]) / dx)) + 1
        cfg["nz"] = int(round((cfg["z_range_mm"][1] - cfg["z_range_mm"][0]) / dx)) + 1
    svd_low = args.svd_low if args.svd_low is not None else cfg["svd_low"]
    svd_high = args.svd_high if args.svd_high is not None else cfg["svd_high"]
    frame_rate = args.frame_rate or meta.get("frame_rate_hz") or 1000.0
    args.frame_rate = frame_rate
    if args.angles:
        rf, acq = select_angles(rf, acq, args.angles, n_frames)
        print(f"Angle subset {args.angles}: transmits {np.round(acq.angles_deg, 2).tolist()}")
    rf_shape = list(map(int, rf.shape))
    print(f"Data shape {rf.shape}; using {n_frames} frames at {frame_rate:g} Hz; backend {backend}")
    rf, on_gpu = rf_to_device(rf, n_frames, xp, args.rf_on_gpu)

    x0, x1 = (v * 1e-3 for v in cfg["x_range_mm"])
    z = np.linspace(cfg["z_range_mm"][0] * 1e-3, cfg["z_range_mm"][1] * 1e-3, cfg["nz"])
    gx_paper = np.linspace(x0, x1, cfg["nx_paper"])
    z_lim_mm = (float(z[0] * 1e3 + 0.1 * (z[-1] - z[0]) * 1e3), float(z[-1] * 1e3 - 0.1 * (z[-1] - z[0]) * 1e3))

    if acq.iq and args.iq_conj != "auto":
        acq.conj_iq = args.iq_conj == "yes"
    elif acq.iq:   # pick the IQ sign convention that focuses (coherent sum energy)
        gxc, gzc = np.linspace(x0, x1, 40), np.linspace(z[0], z[-1], 40)
        acq.conj_iq = False
        e_plain = focus_energy(rf, acq, xp, gxc, gzc)
        acq.conj_iq = True
        e_conj = focus_energy(rf, acq, xp, gxc, gzc)
        acq.conj_iq = e_conj > e_plain
        meta["focus_energy_ratio_conj_over_plain"] = e_conj / e_plain
        print(f"IQ convention: {'conjugated' if acq.conj_iq else 'as stored'} "
              f"(coherent energy conj/plain = {e_conj / e_plain:.3f})")

    # gate-width matching between domains
    z_mid = float(0.5 * (z[0] + z[-1]))
    sig_th, sig_rx = lever_arms(acq, z_mid)
    ratio = sig_th / sig_rx
    cs_rx = sorted(set(cs + [args.c_display]))
    cs_ang = sorted(set(cs_rx + ([] if args.no_matched else [round(c * ratio, 4) for c in cs_rx])))
    calibrate = not args.no_calibration
    keys = method_keys(cs_ang, cs_rx, calibrate)
    sigma = {"ang": sig_th, "rx": sig_rx, "angcal": sig_th, "rxcal": sig_rx}
    k0 = 2 * np.pi * acq.fc / acq.c0
    w_ang = sign_weights(acq.angles_deg)
    s_ang = np.sin(np.deg2rad(np.asarray(acq.angles_deg, dtype=float)))
    # phase slope of B_R B_L^* per metre of scatterer offset (see lr_correlation): null shift = -delta / slope
    slope = {"ang": k0 * (s_ang[w_ang > 0].mean() - s_ang[w_ang < 0].mean()), "rx": -2 * k0 * sig_rx}
    print(f"sigma_theta = {sig_th:.4f}, sigma_rx = {sig_rx:.4f}: angle c matching receive c = c x {ratio:.3f}")

    # paper grid: clutter filter design (one SVD projector per frame block) + maps
    timings = {}
    blocks = make_blocks(n_frames, args.block_frames)
    endpoints = {last for first,last in blocks}
    if not set(args.accumulation_stops).issubset(endpoints):
        raise ValueError('Accumulation frame counts must coincide with complete block ends.')
    if args.calibration_frames is not None and args.calibration_frames not in endpoints:
        raise ValueError('Calibration prefix must coincide with a complete block end.')
    print(f"Beamforming grid 'paper': {len(gx_paper)} x {len(z)} voxels, {len(blocks)} frame block(s) "
          f"{blocks[0][1] - blocks[0][0]} frames each")
    ts = time.perf_counter()
    fields_b, Ps = [], []
    for f0, f1 in blocks:
        fb = beamform_fields(rf[..., f0:f1], gx_paper, z, acq, xp=xp, block_voxels=args.block_voxels)
        Ps.append(svd_temporal_projector(xp.asarray(fb["U"]), svd_low, min(svd_high, f1 - f0)))
        fields_b.append(fb)
    timings["beamform_paper_s"] = time.perf_counter() - ts
    high = min(svd_high, blocks[0][1] - blocks[0][0])
    # left/right phase calibration from the clutter-filtered paper-grid fields
    cal_maps, cal_at, cal_paper = {}, None, None
    if calibrate:
        ts = time.perf_counter()
        nxp, nzp = len(gx_paper), len(z)
        lr = {"ang": np.zeros(nxp * nzp, complex), "rx": np.zeros(nxp * nzp, complex)}
        for (first,last), fb, P in zip(blocks, fields_b, Ps):
            if args.calibration_frames is not None and last > args.calibration_frames:
                continue
            for a in range(0, nxp * nzp, args.chunk_voxels):
                b = min(nxp * nzp, a + args.chunk_voxels)
                U = xp.asarray(fb["U"][a:b]) @ P
                lr["ang"][a:b] += to_np(lr_correlation(U, xp.asarray(fb["Z_ang"][a:b]) @ P,
                                                       xp.asarray(fb["B0"][a:b]) @ P))
                lr["rx"][a:b] += to_np(lr_correlation(U, xp.asarray(fb["Z_rx"][a:b]) @ P, None))
        # both estimates are reported; only the angle one is applied ('angcal'): in synthetic
        # tests the receive estimate is biased by tens of um (half-aperture PSFs are wide and
        # the F-number aperture jumps with the voxel position), the angle one by ~5 um
        for d in ("ang", "rx"):
            cal_maps[d] = smooth_complex(lr[d].reshape(nxp, nzp), gx_paper, z, args.cal_sigma_mm)
        cal_paper = {"ang": cal_maps["ang"].ravel()}
        cal_at = {"ang": complex_interpolator(cal_maps["ang"], gx_paper, z)}
        timings["calibration_s"] = time.perf_counter() - ts
    ts = time.perf_counter()
    acc = None
    for (first,last), fb, P in zip(blocks, fields_b, Ps):
        r = filtered_products(fb, P, keys, xp, args.chunk_voxels, c_rs=args.c_display, cal=cal_paper)
        if acc is None:
            acc = {k: np.zeros_like(v) for k, v in r.items()}
        accumulate(acc, r)
        if last in args.accumulation_stops:
            save_accumulation(args,'paper',last,acc,gx_paper,z,blocks)
    results = {"paper": finalize(acc)}
    timings["products_paper_s"] = time.perf_counter() - ts
    del fields_b

    depth_mm = args.cross_depth_mm if args.cross_depth_mm is not None else cfg["cross_depth_mm"]
    if depth_mm is None:
        iz = choose_depth(results["paper"]["pd"], gx_paper, z, z_lim_mm)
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
        results[name] = stream_products(rf, gx, gz, acq, xp, Ps, blocks, keys, args, args.c_display, name,
                                        cal_at=cal_at)
        timings[f"{name}_s"] = time.perf_counter() - ts

    # ---------------- metrics ----------------
    n_pairs = sum(f1 - f0 - 1 for f0, f1 in blocks)
    summary = {"rf_shape": rf_shape, "frames_used": int(n_frames), "backend": backend,
               "rf_on_gpu": on_gpu, "svd": [svd_low, high], "frame_blocks": [list(b) for b in blocks],
               "angle_subset": args.angles,
               "c_values_receive": cs_rx, "c_values_angle": cs_ang,
               "sigma_theta": sig_th, "sigma_rx": sig_rx, "angle_c_per_receive_c": ratio,
               "calibration": {"enabled": calibrate, "sigma_mm": args.cal_sigma_mm,
                               "prefix_frames": args.calibration_frames or n_frames,
                               "slope_rad_per_mm": {d: float(v) * 1e-3 for d, v in slope.items()}},
               "frame_rate_hz": args.frame_rate, "c_display": args.c_display,
               "sound_speed": acq.c0, "center_frequency": acq.fc, "f_number": acq.f_number,
               "angles_deg_firing_order": np.asarray(acq.angles_deg, float).round(4).tolist(),
               "data": {**meta, "iq_conjugated": bool(acq.conj_iq)} if meta else {"source": str(args.rf)},
               "preset": preset, "x_range_mm": list(cfg["x_range_mm"]), "z_range_mm": list(cfg["z_range_mm"]),
               "accumulation_frames": args.accumulation_stops,
               "cross_section_depth_mm": float(z[iz] * 1e3),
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
        entry = {"domain": DOMAIN_LABEL[dom], "c": c,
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
    pick = ("flow_bg_ratio", "signed_cnr", "auc", "direction_agreement_with_cfi",
            "vessels_resolved", "mean_resolved_width_mm")
    for c in cs_rx:
        ca = round(c * ratio, 4)
        if f"ang_{ca:g}" not in summary["methods"]:
            continue
        pair = {"receive_c": c, "angle_c": ca}
        for d in ("rx", "ang", "angcal"):
            key = f"{d}_{(c if d.startswith('rx') else ca):g}"
            if key in summary["methods"]:
                pair[DOMAIN_LABEL[d]] = {k: summary["methods"][key].get(k) for k in pick}
        summary["matched_pairs"].append(pair)

    # lateral offsets of the UPM tracks from the power-Doppler peaks (map grid), per 2-mm band
    gx_m, gz_m = grids[mname]
    shape_m = (len(gx_m), len(gz_m))
    c_hi = max(cs_rx)
    sel_keys = {f"{d}_{c:g}": R[f"upm_{d}_{c:g}"].reshape(shape_m)
                for d, c in keys if c in (c_hi, args.c_display, round(c_hi * ratio, 4))}
    rows, offs = track_offsets(gx_m * 1e3, gz_m * 1e3, pd_db.reshape(shape_m), R["phase"].reshape(shape_m),
                               sel_keys, z_lim_mm=z_lim_mm)
    edges = np.arange(np.floor(gx_m[0] * 1e3 / 2) * 2, gx_m[-1] * 1e3 + 2, 2.0)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (rows[:, 0] >= lo) & (rows[:, 0] < hi) if rows.size else np.zeros(0, bool)
        if inb.sum() >= 5:
            bands.append({"x_mm": [float(lo), float(hi)], "n": int(inb.sum()),
                          "median_offset_um": {k: float(np.median(v[inb]) * 1e3) for k, v in offs.items()}})
    summary["track_offsets"] = {"n_tracks": int(len(rows)), "bands": bands,
                                "median_abs_offset_um": {k: float(np.median(np.abs(v)) * 1e3) if v.size else None
                                                         for k, v in offs.items()}}

    if calibrate:  # estimated null shifts (um), PD-weighted over flow pixels of the paper grid
        pdp = results["paper"]["pd"].reshape(len(gx_paper), len(z))
        flow_p = to_db(np.sqrt(pdp)) > FLOW_DB
        shifts = {d: -np.angle(cal_maps[d]) / slope[d] * 1e6 for d in ("ang", "rx")}
        cb = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m2 = flow_p & ((gx_paper * 1e3 >= lo) & (gx_paper * 1e3 < hi))[:, None]
            if m2.sum() >= 5:
                cb.append({"x_mm": [float(lo), float(hi)], "n_flow_pixels": int(m2.sum()),
                           **{f"null_shift_{d}_um": float(np.average(shifts[d][m2], weights=pdp[m2]))
                              for d in shifts}})
        summary["calibration"]["bands"] = cb

    summary["timings_s"]["total_s"] = time.perf_counter() - t0
    np.savez_compressed(args.out / "arrays.npz",
                        **{f"{g}_x_mm": grids[g][0] * 1e3 for g in results},
                        **{f"{g}_z_mm": grids[g][1] * 1e3 for g in results},
                        **{f"{g}_{k}": v.reshape(len(grids[g][0]), len(grids[g][1])).astype(np.float32)
                           for g in results for k, v in results[g].items()},
                        **({f"paper_null_shift_{d}_um": (-np.angle(cal_maps[d]) / slope[d] * 1e6).astype(np.float32)
                            for d in cal_maps}),
                        n_pairs=n_pairs, sigma_theta=sig_th, sigma_rx=sig_rx)
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    make_figures(args, grids, results, summary, cs_rx, ratio, n_pairs,
                 null_shift={d: -np.angle(cal_maps[d]) / slope[d] * 1e6 for d in cal_maps})
    print_table(summary)
    print(f"Total {summary['timings_s']['total_s']:.0f} s. Outputs written to {args.out}")


def print_table(summary):
    def f(v, n=2):
        return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
    doms = [d for d in ("receive", "angle", "receive, calibrated", "angle, calibrated")
            if summary["matched_pairs"] and d in summary["matched_pairs"][0]]
    short = {"receive": "rx", "angle": "ang", "receive, calibrated": "rx-cal", "angle, calibrated": "ang-cal"}
    print(f"\nMatched gate widths (angle c = receive c x {summary['angle_c_per_receive_c']:.3f}), "
          f"metrics on the '{summary['metrics_grid']}' grid:")
    for metric, n in (("signed_cnr", 2), ("auc", 3), ("vessels_resolved", 0)):
        print(f"  {metric:<17}" + "".join(f"{short[d]:>9}" for d in doms))
        for p in summary["matched_pairs"]:
            lab = f"  rx c={p['receive_c']:g} / ang c={p['angle_c']:g}"
            print(f"{lab:<19}" + "".join(f"{f(p[d].get(metric), n):>9}" for d in doms))
    to = summary.get("track_offsets", {})
    if to.get("bands"):
        keys = list(to["bands"][0]["median_offset_um"])
        print(f"\nTrack offset from the power-Doppler peak [um], median per lateral band ({to['n_tracks']} tracks):")
        print(f"  {'x band [mm]':<14}" + "".join(f"{k:>14}" for k in keys))
        for b in to["bands"]:
            print(f"  {b['x_mm'][0]:>5.0f} to {b['x_mm'][1]:<5.0f} " + "".join(
                f"{b['median_offset_um'][k]:>14.0f}" for k in keys))
    cb = summary.get("calibration", {}).get("bands")
    if cb:
        print("\nEstimated null shifts from the left/right phase [um] (PD-weighted, flow pixels;"
              " receive = diagnostic only):")
        for b in cb:
            print(f"  {b['x_mm'][0]:>5.0f} to {b['x_mm'][1]:<5.0f}  angle {b['null_shift_ang_um']:>+6.0f}   "
                  f"receive {b['null_shift_rx_um']:>+6.0f}")


def make_figures(args, grids, results, summary, cs_rx, ratio, n_pairs, null_shift=None):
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
    c_snd, f_c = summary.get("sound_speed", 1481.0), summary.get("center_frequency", 15.625e6)
    vel = (c_snd * args.frame_rate * R["phase"] / (4 * np.pi * f_c)).reshape(shape).T * 1e3
    vel_all = vel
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
        m = UPM_DISPLAY_SIGN * R[key].reshape(shape).T / (2 * np.pi * n_pairs)
        lim = max(np.percentile(np.abs(m), 99.5), 1e-6)
        im = a.imshow(m, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        a.set_title(title + "\n[signed gated fraction, + toward probe]")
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
                ax[1].plot(x_mm, UPM_DISPLAY_SIGN * prof(key) / (2 * np.pi * n_pairs), color=col, lw=0.8,
                           label=lab)
        for p in summary["profile"]["pd_peaks"]:
            for a in ax:
                a.axvspan(p["x_mm"] - 0.3, p["x_mm"] + 0.3, color="0.9", zorder=0)
        ax[1].set_ylabel("UPM [gated fraction, + toward probe]")
        ax[1].set_xlabel("x [mm]")
        ax[1].legend(loc="upper right", fontsize=8)
        fig.savefig(args.out / "fig_profiles.png", dpi=150)
        plt.close(fig)

    meth = summary["methods"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for dom, col, ls, lab in (("rx", "#1F4E79", "-", "Receive UPM"), ("ang", "#C0504D", "-", "Angle-UPM"),
                              ("rxcal", "#1F4E79", "--", "Receive UPM, calibrated"),
                              ("angcal", "#C0504D", "--", "Angle-UPM, calibrated")):
        ent = sorted((e for e in meth.values() if e["domain"] == DOMAIN_LABEL[dom]),
                     key=lambda e: e["c_over_sigma"])
        if not ent:
            continue
        xs = [e["c_over_sigma"] for e in ent]
        for a, k in zip(ax, ("signed_cnr", "auc", "mean_resolved_width_mm")):
            ys = [np.nan if e.get(k) is None else e[k] * (1e3 if k.endswith("_mm") else 1) for e in ent]
            a.plot(xs, ys, "o", ls=ls, color=col, label=lab, mfc="white" if ls == "--" else col)
    pdw = summary.get("profile", {}).get("pd_mean_width_mm")
    if pdw:
        ax[2].axhline(pdw * 1e3, color="k", ls="--", label="Power Doppler")
    for a, lab in zip(ax, ("signed CNR (flow vs background)", "AUC of |UPM|", "mean resolved width [um]")):
        a.set_xscale("log")
        gate_widths = [e["c_over_sigma"] for e in meth.values()]
        a.set_xlim(0.9 * min(gate_widths), 1.1 * max(gate_widths))
        a.set_xlabel("c / sigma  (equal value = equal gate width)")
        a.set_ylabel(lab)
        a.legend(fontsize=8)
    fig.savefig(args.out / "fig_c_sweep.png", dpi=150)
    plt.close(fig)

    # colour Doppler velocity shown only where the UPM gate fires (same units as colour Doppler)
    cands = [("rx", c_hi, f"Receive UPM, c = {c_hi:g}"),
             ("angcal" if f"upm_angcal_{c_hi_ang:g}" in R else "ang", c_hi_ang,
              f"Angle-UPM{' calibrated' if f'upm_angcal_{c_hi_ang:g}' in R else ''}, c = {c_hi_ang:g} (same gate)"),
             ("angcal" if f"upm_angcal_{cd:g}" in R else "ang", cd,
              f"Angle-UPM{' calibrated' if f'upm_angcal_{cd:g}' in R else ''}, c = {cd:g}")]
    vlim = np.nanpercentile(np.abs(vel), 99) if np.isfinite(vel).any() else 1
    fig, ax = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = ax.ravel()
    im = ax[0].imshow(vel, extent=ext, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto")
    ax[0].set_title("Colour Doppler [mm/s], + toward probe")
    fig.colorbar(im, ax=ax[0])
    flow_px = (pd_db > FLOW_DB).ravel()
    for a, (dom, c, lab) in zip(ax[1:], cands):
        key = f"upm_{dom}_{c:g}"
        if key not in R:
            a.axis("off")
            continue
        # direction-consistent gated fraction minus its local background (lateral running median
        # over 0.6 mm, removes the slowly varying haze of side-lobe leakage) -> opacity, 1 at the
        # 99th percentile over flow pixels
        from scipy.ndimage import median_filter
        g = (-np.sign(R["phase"]) * R[key] / (2 * np.pi * n_pairs)).reshape(shape)
        nwin = max(3, int(round(0.6e-3 / float(np.median(np.diff(gx))))) | 1)
        top = (g - median_filter(g, size=(nwin, 1), mode="nearest")).ravel()
        hi = np.percentile(top[flow_px], 99) if flow_px.any() else top.max()
        alpha = np.clip(top / max(hi, 1e-9), 0, 1).reshape(shape).T
        a.imshow(np.ones_like(alpha), extent=ext, cmap="gray", vmin=0, vmax=1, aspect="auto")
        im = a.imshow(vel_all, extent=ext, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", alpha=alpha)
        a.set_title(f"Colour Doppler where the gate fires\n{lab} [mm/s]", fontsize=10)
        fig.colorbar(im, ax=a)
    for a in ax:
        a.set_xlabel("x [mm]")
        a.set_ylabel("z [mm]")
    fig.savefig(args.out / "fig_upm_velocity.png", dpi=150)
    plt.close(fig)

    if null_shift:
        gxp, gzp = grids["paper"]
        Rpp = results["paper"]
        extp = [gxp[0] * 1e3, gxp[-1] * 1e3, gzp[-1] * 1e3, gzp[0] * 1e3]
        pdp_db = to_db(np.sqrt(Rpp["pd"])).reshape(len(gxp), len(gzp)).T
        fig, ax = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
        for a, d, lab in ((ax[0, 0], "ang", "angle"), (ax[0, 1], "rx", "receive")):
            sh = np.where(pdp_db > -30, null_shift[d].T, np.nan)
            im = a.imshow(sh, extent=extp, cmap="RdBu_r", vmin=-200, vmax=200, aspect="auto")
            a.set_title(f"Estimated {lab}-null shift [um] (PD > -30 dB)")
            fig.colorbar(im, ax=a)
        key = f"upm_angcal_{cd:g}"
        if key in R:
            m = UPM_DISPLAY_SIGN * R[key].reshape(shape).T / (2 * np.pi * n_pairs)
            lim = max(np.percentile(np.abs(m), 99.5), 1e-6)
            im = ax[1, 0].imshow(m, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
            ax[1, 0].set_title(f"Angle-UPM calibrated, c = {cd:g}\n[signed gated fraction, + toward probe]")
            fig.colorbar(im, ax=ax[1, 0])
        for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
            a.set_xlabel("x [mm]")
            a.set_ylabel("z [mm]")
        if "profile" in results:
            px, pz = grids["profile"]
            Rp = results["profile"]
            x_mm = px * 1e3
            for dom, c, col, lab in (("rx", c_hi, "#1F4E79", f"Receive UPM, c={c_hi:g}"),
                                     ("ang", c_hi, "#E3A08F", f"Angle-UPM, c={c_hi:g}"),
                                     ("angcal", c_hi, "#8B1A1A", f"Angle-UPM calibrated, c={c_hi:g}")):
                k = f"upm_{dom}_{c:g}"
                if k in Rp:
                    ax[1, 1].plot(x_mm, UPM_DISPLAY_SIGN * Rp[k].reshape(len(px), len(pz)).mean(1)
                                  / (2 * np.pi * n_pairs),
                                  color=col, lw=0.8, label=lab)
            for p in summary["profile"]["pd_peaks"]:
                ax[1, 1].axvline(p["x_mm"], color="0.6", lw=0.6, ls=":")
            ax[1, 1].set_title(f"Profiles at z = {summary['profile']['depth_mm']:.2f} mm (dotted: PD peaks)")
            ax[1, 1].set_xlabel("x [mm]")
            ax[1, 1].set_ylabel("UPM [gated fraction, + toward probe]")
            ax[1, 1].legend(fontsize=8)
        fig.savefig(args.out / "fig_calibration.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
