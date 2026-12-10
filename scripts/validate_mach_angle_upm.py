"""Compare Angle-UPM from mach per-transmit images with the repository DAS."""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def synchronized_timing(cp, operation):
    cp.cuda.Device().synchronize()
    start = perf_counter()
    value = operation()
    cp.cuda.Device().synchronize()
    return value, perf_counter() - start


def analytic_rf(cp, rf, upsample=4):
    """Keep the RF carrier so mach can sum complex signals without phase rotation."""
    channels = cp.asarray(rf.transpose(1, 0, 2), dtype=cp.float32, order="C")
    n = channels.shape[1]
    spectrum = cp.fft.fft(channels, axis=1)
    spectrum[:, 1:(n + 1) // 2] *= 2
    spectrum[:, (n + 1) // 2:] = 0
    return cp.ascontiguousarray(cp.fft.ifft(spectrum, n=n * upsample, axis=1) * upsample)


def xyz(cp, x, z):
    return cp.asarray(np.column_stack((x, np.zeros_like(x), z)), dtype=cp.float32)


def mach_per_angle(cp, mach, rf, x, z, acq, frame_chunk):
    from angle_upm.beamform import element_x, grid_voxels, plane_tx_delay

    gx, gz = grid_voxels(x, z)
    scan = xyz(cp, gx, gz)
    elements = element_x(acq)
    rx = xyz(cp, elements, np.zeros_like(elements))
    n_frames = rf.shape[-1]
    images = cp.empty((len(gx), n_frames, len(acq.angles_deg)), dtype=cp.complex64)
    times = {"analytic_rf_and_transfer_s": 0., "mach_calls_s": 0.}
    upsample = 4
    for k, angle in enumerate(np.deg2rad(acq.angles_deg)):
        tx = cp.asarray(plane_tx_delay(gx, gz, angle, acq))
        for first in range(0, n_frames, frame_chunk):
            last = min(first + frame_chunk, n_frames)
            channel, elapsed = synchronized_timing(
                cp, lambda: analytic_rf(cp, rf[:, :, k, first:last], upsample)
            )
            times["analytic_rf_and_transfer_s"] += elapsed
            output, elapsed = synchronized_timing(cp, lambda: cp.asarray(mach.beamform(
                channel_data=channel, rx_coords_m=rx, scan_coords_m=scan,
                tx_wave_arrivals_s=tx, rx_start_s=acq.rx_start_s,
                sampling_freq_hz=acq.fs * upsample, sound_speed_m_s=acq.c0,
                f_number=acq.f_number,
                modulation_freq_hz=0.0,  # analytic RF retains the carrier
            )))
            times["mach_calls_s"] += elapsed
            target = images[:, first:last, k]
            if output.shape != target.shape or output.dtype.kind != "c":
                raise RuntimeError(f"Unexpected mach output {output.shape}, {output.dtype}; "
                                   f"expected complex {target.shape}")
            target[...] = output
        print(f"mach completed transmit {np.rad2deg(angle):+.1f} deg", flush=True)
    return images, times


def maps(cp, u, z, low, high, c, projector=None):
    from angle_upm.core import kasai, svd_temporal_projector, upm_phase_sums

    if projector is None:
        projector = svd_temporal_projector(u, low, high)
    u, z = u @ projector, z @ projector
    phase, pd = kasai(u)
    upm = -upm_phase_sums(u, z, c)["UPM"] / (2 * np.pi * (u.shape[1] - 1))
    return phase, pd, upm


def wrap_boundary_diagnostic(cp, u, z, ref_u, ref_z, projector, flow, c, out):
    """Compare per-pair wrap counts on reference flow pixels."""
    from angle_upm.core import upm_fields

    def terms(u, z):
        s0, s1, s2 = upm_fields(u, z, c)
        return cp.stack([
            cp.angle(s1[:, :-1] * cp.conj(-s2[:, 1:])),
            cp.angle(s2[:, :-1] * cp.conj(-s1[:, 1:])),
            cp.angle(s1[:, :-1] * cp.conj(s0[:, 1:])),
            cp.angle(s2[:, :-1] * cp.conj(-s0[:, 1:])),
        ])

    a = terms((u @ projector)[flow], (z @ projector)[flow])
    b = terms((ref_u @ projector)[flow], (ref_z @ projector)[flow])
    def turns(t):
        return cp.rint((t[2] + t[3] - t[0] - t[1]) / (2 * np.pi))
    ca, cb = turns(a), turns(b)
    eligible = (ca != 0) | (cb != 0)
    disagreement = (ca != cb) & eligible
    distance = cp.min(np.pi - cp.abs(b), axis=0)
    branch_jump = cp.any(cp.abs(a - b) > np.pi, axis=0)
    edges = (0., .01, .03, .10, .30, np.inf)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (distance >= lo) & (distance < hi)
        count = int(cp.count_nonzero(band & eligible))
        diff = int(cp.count_nonzero(band & disagreement))
        rows.append(dict(distance_lo_rad=lo, distance_hi_rad=hi if np.isfinite(hi) else None,
                         all_pairs=int(cp.count_nonzero(band)), active_pairs=count,
                         divergent_pairs=diff, disagreement_rate=diff / count if count else None,
                         divergent_pairs_with_branch_jump=int(
                             cp.count_nonzero(band & disagreement & branch_jump))))
    # Analyze the particular phase products that jump on divergent pairs.
    product_jump = (cp.abs(a - b) > np.pi) & disagreement[None, ...]
    mach_distance = cp.maximum(0, np.pi - cp.abs(a))
    das_distance = cp.maximum(0, np.pi - cp.abs(b))
    circular_shift = cp.abs(cp.angle(cp.exp(1j * (a - b))))
    product_rows = []
    for product in range(4):
        selected = product_jump[product]
        for mach_rad, das_rad, shift_rad in zip(
            cp.asnumpy(mach_distance[product][selected]),
            cp.asnumpy(das_distance[product][selected]),
            cp.asnumpy(circular_shift[product][selected]),
        ):
            product_rows.append((f"P{product + 1}", float(mach_rad),
                                 float(das_rad), float(shift_rad)))
    import csv
    with (out / "wrap_jump_products.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("product", "mach_distance_rad", "das_distance_rad",
                         "circular_shift_rad"))
        writer.writerows(product_rows)

    thresholds = (.03, .10, .30)
    total = int(cp.count_nonzero(product_jump))
    pair_count = int(cp.count_nonzero(cp.any(product_jump, axis=0)))
    cutoff_rows = []
    for cutoff in thresholds:
        small = product_jump & (circular_shift <= cutoff)
        both_near = product_jump & (mach_distance <= cutoff) & (das_distance <= cutoff)
        cutoff_rows.append(dict(
            cutoff_rad=cutoff,
            jumps_with_circular_shift_at_most_cutoff=int(cp.count_nonzero(small)),
            jumps_with_both_sides_within_cutoff=int(cp.count_nonzero(both_near)),
            divergent_pairs_with_any_small_jump=int(cp.count_nonzero(cp.any(small, axis=0))),
            divergent_pairs_with_only_small_jumps=int(cp.count_nonzero(
                cp.any(product_jump, axis=0) & ~cp.any(product_jump & ~small, axis=0))),
        ))
    report = dict(flow_pixels=int(cp.count_nonzero(flow)), bins=rows,
                  divergent_pairs=int(cp.count_nonzero(disagreement)),
                  divergent_pairs_with_jumps=pair_count, jumping_products=total,
                  jump_cutoffs=cutoff_rows)
    (out / "wrap_boundary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare(mach_maps, reference_maps):
    phase, power, upm = mach_maps
    ref_phase, ref_power, ref_upm = reference_maps
    flow = ref_power > .01 * ref_power.max()
    signed = flow & (upm != 0) & (ref_upm != 0)
    return {
        "reference_pd_flow_pixels": int(flow.sum()),
        "nonzero_upm_overlap_flow_pixels": int(signed.sum()),
        "upm_sign_agreement_on_overlap": (
            float(np.mean(np.sign(upm[signed]) == np.sign(ref_upm[signed])))
            if signed.any() else None
        ),
        "upm_map_correlation": float(np.corrcoef(upm, ref_upm)[0, 1]),
        "pd_map_correlation": float(np.corrcoef(power, ref_power)[0, 1]),
        "kasai_wrapped_phase_mae_rad_on_reference_flow": (
            float(np.mean(np.abs(np.angle(np.exp(1j * (phase[flow] - ref_phase[flow]))))))
            if flow.any() else None
        ),
    }


def synthetic_groups(x, z, data, meta, n_frames):
    phase, pd, upm = (array.reshape(len(x), len(z)) for array in data)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    targets = meta["targets"]
    groups = [[target] for target in targets[:2]] + [targets[2:]]
    rows = []
    duration = (n_frames - 1) / meta["frame_rate_hz"]
    for group in groups:
        mask = np.zeros_like(pd, dtype=bool)
        for t in group:
            x0, x1 = sorted((t["x0"], t["x0"] + duration * t["vx"]))
            z0, z1 = sorted((t["z0"], t["z0"] + duration * t["vz"]))
            mask |= ((xx >= x0 - .20e-3) & (xx <= x1 + .20e-3)
                     & (zz >= z0 - .15e-3) & (zz <= z1 + .15e-3))
        peak = np.unravel_index(np.argmax(np.where(mask, pd, -np.inf)), pd.shape)
        gate = np.unravel_index(np.argmax(np.where(mask, np.abs(upm), -np.inf)), upm.shape)
        expected = int(-np.sign(group[0]["vz"]))
        rows.append(dict(target_x_mm=[t["x0"] * 1e3 for t in group],
                         pd_peak_x_mm=float(xx[peak] * 1e3), pd_peak_z_mm=float(zz[peak] * 1e3),
                         expected_toward_positive_sign=expected,
                         kasai_sign=int(np.sign(phase[peak])), upm_sign=int(np.sign(upm[gate])),
                         pd_peak_fraction_of_global=float(pd[peak] / pd.max()),
                         upm_peak_x_mm=float(xx[gate] * 1e3),
                         upm_peak_z_mm=float(zz[gate] * 1e3),
                         upm_at_peak=float(upm[gate]),
                         kasai_sign_at_upm_peak=int(np.sign(phase[gate])),
                         upm_peak_pd_fraction_of_global=float(pd[gate] / pd.max()),
                         nearest_target_sample_distance_um=float(min(
                             np.min(np.abs(np.asarray(x) - t["x0"])) for t in group) * 1e6)))
    return rows


def synthetic_direction_failures(groups, min_power_fraction=.01):
    """Check every reported beamformer, using the phase and power at the UPM peak.

    The broad legacy search can select a weak off-target residue. Record the
    selected coordinates and reject peaks outside the same 1%-of-peak PD support
    used for the beamformer comparison. This is a diagnostic consistency check,
    not a truth-matched localization or separation detector.
    """
    failures = []
    for beamformer, rows in groups.items():
        for index, row in enumerate(rows):
            expected = row["expected_toward_positive_sign"]
            checks = {
                "UPM sign": row["upm_sign"] == expected,
                "Kasai sign at PD peak": row["kasai_sign"] == expected,
                "Kasai sign at UPM peak": row["kasai_sign_at_upm_peak"] == expected,
                "PD support at UPM peak": row["upm_peak_pd_fraction_of_global"] >= min_power_fraction,
            }
            for name, passed in checks.items():
                if not passed:
                    failures.append({"beamformer": beamformer, "group_index": index,
                                     "target_x_mm": row["target_x_mm"], "check": name})
    return failures


def figure(out, x, z, current, reference, filename="comparison.png"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    extent = [x[0] * 1e3, x[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3]
    limit = max(np.abs(current[2]).max(), np.abs(reference[2]).max(), 1e-6)
    for row, title, (phase, pd, upm) in zip(axes, ("mach", "Repository DAS"), (current, reference)):
        db = 10 * np.log10(np.maximum(pd / max(pd.max(), 1e-20), 1e-8))
        for ax, values, name, cmap, lo, hi in zip(
            row, (db, np.where(db > -25, phase, np.nan), upm),
            ("Power Doppler (dB)", "Kasai phase (rad)", "Angle-UPM"),
            ("hot", "RdBu_r", "RdBu_r"), (-35, -np.pi, -limit), (0, np.pi, limit),
        ):
            picture = ax.imshow(values.reshape(len(x), len(z)).T, extent=extent,
                                aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
            ax.set(title=f"{title}: {name}", xlabel="x (mm)", ylabel="depth (mm)")
            fig.colorbar(picture, ax=ax)
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=("synthetic", "mbtrace"))
    parser.add_argument("--rf", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--frame-chunk", type=int, default=12)
    parser.add_argument("--c", type=float, default=.1, help="Angle-UPM c, shared by both beamformers")
    parser.add_argument("--shared-projector", action="store_true",
                        help="also filter mach output with the repository DAS projector")
    parser.add_argument("--wrap-diagnostic", action="store_true",
                        help="bin active frame pairs by distance to a reference phase-wrap boundary")
    args = parser.parse_args()
    if args.wrap_diagnostic:
        args.shared_projector = True
    if args.frame_chunk < 1 or args.c <= 0:
        parser.error("Frame chunk and c must be positive")

    repo = Path.cwd()
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
    import cupy as cp
    import mach
    import matplotlib
    matplotlib.use("Agg")
    from angle_upm.beamform import Acquisition, beamform_fields
    from angle_upm.core import angle_fields, svd_temporal_projector
    from run_mbtrace import PRESETS, load_rf

    acq = Acquisition()
    config = PRESETS[args.preset]
    rf = load_rf(args.rf)
    frames = min(rf.shape[-1], args.max_frames or (40 if args.preset == "synthetic" else 100))
    if frames <= config["svd_low"] or frames < 2:
        parser.error("Too few frames for the selected clutter filter")
    if rf.shape[1:3] != (acq.n_elements, len(acq.angles_deg)):
        parser.error(f"Unexpected RF dimensions {rf.shape}")
    rf = rf[..., :frames]
    x = np.linspace(*config["x_range_mm"], config["nx_paper"]) * 1e-3
    z = np.linspace(*config["z_range_mm"], config["nz"]) * 1e-3
    args.out.mkdir(parents=True, exist_ok=True)

    image_stack, timings = mach_per_angle(cp, mach, rf, x, z, acq, args.frame_chunk)
    (u, null), timings["angle_fields_s"] = synchronized_timing(
        cp, lambda: angle_fields(image_stack, acq.angles_deg, angle_axis=-1)
    )
    del image_stack
    baseline, timings["repo_das_all_fields_s"] = synchronized_timing(
        cp, lambda: beamform_fields(rf, x, z, acq, xp=cp, block_voxels=8192)
    )
    low, high = config["svd_low"], min(config["svd_high"], frames)
    current, timings["mach_postprocessing_s"] = synchronized_timing(
        cp, lambda: maps(cp, u, null, low, high, args.c)
    )
    ref_u, ref_z = cp.asarray(baseline["U"]), cp.asarray(baseline["Z_ang"])
    projector = svd_temporal_projector(ref_u, low, high)
    reference = maps(cp, ref_u, ref_z, low, high, args.c, projector)
    shared_report = None
    if args.shared_projector:
        shared_gpu = maps(cp, u, null, low, high, args.c, projector)
        shared = tuple(map(cp.asnumpy, shared_gpu))
        figure(args.out, x, z, shared, tuple(map(cp.asnumpy, reference)),
               filename="shared_projector.png")
        np.savez_compressed(args.out / "shared_projector.npz",
                            mach_phase=shared[0], mach_pd=shared[1], mach_upm=shared[2])
        shared_report = compare(shared, tuple(map(cp.asnumpy, reference)))
        # Cross-product mismatch compares Z/U without dividing by faint samples.
        # It is zero if each beamformer differs only by a common complex gain.
        flow = reference[1] > .01 * reference[1].max()
        if args.wrap_diagnostic:
            wrap_report = wrap_boundary_diagnostic(cp, u, null, ref_u, ref_z,
                                                   projector, flow, args.c, args.out)
        null_report = {}
        for name, filt in (("unfiltered", None), ("shared_projector", projector)):
            um, zm, ur, zr = (u, null, ref_u, ref_z)
            if filt is not None:
                um, zm, ur, zr = (field @ filt for field in (um, zm, ur, zr))
            left, right = zm[flow] * ur[flow], zr[flow] * um[flow]
            denom = cp.linalg.norm(left) + cp.linalg.norm(right)
            null_report[name] = (
                float(cp.linalg.norm(left - right) / denom) if float(denom) > 0 else None
            )
    current, reference = tuple(map(cp.asnumpy, current)), tuple(map(cp.asnumpy, reference))
    if not all(np.isfinite(a).all() for a in (*current, *reference)):
        raise RuntimeError("Non-finite pixels in comparison")
    report = dict(mach_version=version("mach-beamform"), cupy_version=cp.__version__,
                  preset=args.preset, frames=frames, angles_deg=acq.angles_deg.tolist(),
                  grid_shape=[len(x), len(z)], c=args.c, svd=[low, high],
                  timings_s=timings, comparison=compare(current, reference))
    if args.wrap_diagnostic:
        report["wrap_boundary"] = wrap_report
    if shared_report is not None:
        report["shared_projector_comparison"] = shared_report
        report["relative_angle_null_cross_product_mismatch"] = null_report
    if args.preset == "synthetic":
        meta = json.loads(args.rf.with_suffix(".json").read_text())
        report["synthetic_groups"] = {
            "mach": synthetic_groups(x, z, current, meta, frames),
            "repo_das": synthetic_groups(x, z, reference, meta, frames),
        }
        report["synthetic_direction_failures"] = synthetic_direction_failures(report["synthetic_groups"])
    np.savez_compressed(args.out / "arrays.npz", x_m=x, z_m=z,
                       mach_phase=current[0], mach_pd=current[1], mach_upm=current[2],
                       reference_phase=reference[0], reference_pd=reference[1], reference_upm=reference[2])
    figure(args.out, x, z, current, reference)
    content = json.dumps(report, indent=2)
    (args.out / "summary.json").write_text(content + "\n")
    print(content)
    if args.preset == "synthetic" and report["synthetic_direction_failures"]:
        failed = "; ".join(f"{r['beamformer']} group {r['group_index']}: {r['check']}"
                           for r in report["synthetic_direction_failures"])
        raise SystemExit("Synthetic direction check failed; inspect the saved peak coordinates and "
                         "power support. A coarse grid can miss the UPM gate; use "
                         "scripts/diagnose_synthetic_sign.py for a controlled refinement. " + failed)


if __name__ == "__main__":
    main()
