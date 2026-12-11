"""Prepare manuscript figures from saved maps and numerical tables, without beamforming.

Run once with --results to collect compact derived inputs. Subsequent runs can
use --inputs instead. Both modes check plotted scores against the saved tables.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import rankdata

COLORS = {"rx": "#454D55", "ang": "#24597D", "angcal": "#A34336"}
CFI_COLOR = "#3E775E"
LABELS = {"rx": "Receive UPM", "ang": "Angle-UPM", "angcal": "Calibrated Angle-UPM"}
MARKERS = {"rx": "s", "ang": "o", "angcal": "^"}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def db_power(pd):
    return np.maximum(20 * np.log10(np.maximum(np.sqrt(pd), 1e-30) / np.sqrt(pd).max()), -80)


def scores(m, pd_db, phase):
    flow, bg = pd_db > -20, pd_db < -35
    p, n = np.abs(m[flow]), np.abs(m[bg])
    ranks = rankdata(np.concatenate((p, n)))
    auc = (ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
    cnr = np.mean(-np.sign(phase[flow]) * m[flow]) / np.std(m[bg])
    return {"auc": float(auc), "signed_cnr": float(cnr)}


def collect(results, destination):
    result = {}
    sources = {
        "synthetic": results / "simus_direction",
        "reference": results / "ulm43_1200",
        "example": results / "ulm43_pair_11_iqplain",
        "mbtrace": results / "mbtrace_cal",
    }
    synthetic_keys = ("map_x_mm", "map_z_mm", "map_pd", "map_phase", "n_pairs",
                      "map_upm_rx_0.32", "map_upm_ang_0.0526", "profile_x_mm",
                      "profile_z_mm", "profile_pd", "profile_phase", "profile_upm_rx_0.32", "profile_upm_ang_0.0526")
    reference_keys = ("map_pd", "map_phase")
    example_keys = ("map_x_mm", "map_z_mm", "map_pd", "map_phase", "n_pairs", "map_upm_rx_0.32",
                    "map_upm_ang_0.1725", "map_upm_angcal_0.1725")
    mbtrace_keys = ("map_x_mm", "map_z_mm", "map_pd", "map_phase", "n_pairs", "map_upm_rx_0.32",
                    "map_upm_ang_0.0526", "profile_x_mm", "profile_z_mm", "profile_pd", "profile_phase", "profile_upm_rx_0.32",
                    "profile_upm_ang_0.0526", "profile_upm_angcal_0.0526")
    for prefix, keys in zip(sources, (synthetic_keys, reference_keys, example_keys, mbtrace_keys)):
        with np.load(sources[prefix] / "arrays.npz") as data:
            for key in keys:
                result[f"{prefix}__{key}"] = data[key]
    synth = json.loads((sources["synthetic"] / "summary.json").read_text())
    ex = json.loads((sources["example"] / "summary.json").read_text())
    assert ex["data"]["first_frame"] == 60000 and ex["frames_used"] == 1200
    assert sorted(ex["angles_deg_firing_order"]) == [-11, 0, 11]
    assert not ex["data"]["iq_conjugated"]
    result["synthetic__velocity_scale"] = (synth["sound_speed"] * synth["frame_rate_hz"]
                                               / (4 * np.pi * synth["center_frequency"]) * 1e3)
    for prefix in ("example", "mbtrace"):
        metadata = json.loads((sources[prefix] / "summary.json").read_text())
        # Older MBTrace summaries predate these explicit metadata fields.
        result[f"{prefix}__velocity_scale"] = (metadata.get("sound_speed", 1481.0) * metadata.get("frame_rate_hz", 1000.0)
                                                / (4 * np.pi * metadata.get("center_frequency", 15.625e6)) * 1e3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **result)
    return result


def save(fig, out, name):
    for suffix in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else None
        fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.03, metadata=metadata)
    plt.close(fig)


def conventional_doppler_profile(phase, power, reference_peak, velocity_scale, threshold_db=-25.):
    """Circular mean of rowwise Kasai phases passing the PD display mask.

    This averages unit phasors across the saved depth rows, not wrapped phase
    values or temporal frames. The saved profiles contain the argument of the
    lag-one correlation, not its magnitude, so this is explicitly an equal-row
    circular mean rather than a sum of the original complex correlations.
    """
    phase, power = np.asarray(phase, dtype=float), np.asarray(power, dtype=float)
    if phase.ndim != 2 or phase.shape != power.shape or reference_peak <= 0:
        raise ValueError('Phase and power must share an (x, depth-row) grid and a positive PD reference.')
    valid = (np.isfinite(phase) & np.isfinite(power)
             & (power > reference_peak * 10.**(threshold_db / 10.)))
    count = valid.sum(axis=1)
    phasors = np.where(valid, np.exp(1j * phase), 0.).sum(axis=1)
    velocity = np.full(phase.shape[0], np.nan)
    defined = (count > 0) & (np.abs(phasors) > 1e-12)
    velocity[defined] = np.angle(phasors[defined]) * float(velocity_scale)
    return velocity, count


def add_conventional_profile(ax, data, prefix, stride=1, legend_ax=None):
    """Add a physical-velocity axis alongside the signed UPM phase-sum axis."""
    get = lambda name: data[f'{prefix}__{name}']
    scale = float(get('velocity_scale'))
    velocity, count = conventional_doppler_profile(get('profile_phase'), get('profile_pd'),
                                                  float(get('map_pd').max()), scale)
    other = ax.twinx()
    other.plot(get('profile_x_mm')[::stride], velocity[::stride], color=CFI_COLOR,
               lw=.9, ls='--', label='Conventional color Doppler (right axis)')
    other.set_ylabel('Velocity (mm/s)', color=CFI_COLOR, fontsize=8)
    other.tick_params(axis='y', labelcolor=CFI_COLOR, labelsize=7)
    other.spines['right'].set_color(CFI_COLOR)
    other.spines['top'].set_visible(False)
    other.set_ylim(-np.pi * scale, np.pi * scale)
    # Align zero while keeping the two units explicitly separate.
    magnitude = max(abs(v) for v in ax.get_ylim())
    ax.set_ylim(-magnitude, magnitude)
    handles, labels = ax.get_legend_handles_labels()
    extra, names = other.get_legend_handles_labels()
    if legend_ax is not None:
        legend_ax.axis('off')
        legend_ax.legend(handles + extra, labels + names, fontsize=7, frameon=False,
                         loc='center', ncol=2)
    else:
        ax.legend(handles + extra, labels + names, fontsize=6.8, frameon=False, ncol=2)
    return {'quantity': 'Kasai velocity from equal-row circular phase mean',
            'depth_rows_mm': get('profile_z_mm').tolist(), 'pd_threshold_db': -25.,
            'pd_reference': 'peak power in the corresponding saved map',
            'x_samples': len(velocity), 'displayed_stride': stride,
            'finite_velocity_samples': int(np.isfinite(velocity).sum()),
            'accepted_row_samples': int(count.sum()), 'nyquist_velocity_mm_s': np.pi * scale}


def conventional_profile_rows(data):
    """Full-resolution profile values, including gaps, for independent checking."""
    rows = []
    for prefix in ('synthetic', 'mbtrace'):
        get = lambda name: data[f'{prefix}__{name}']
        velocity, count = conventional_doppler_profile(get('profile_phase'), get('profile_pd'),
            float(get('map_pd').max()), float(get('velocity_scale')))
        rows.extend(dict(dataset=prefix, x_mm=float(x), velocity_mm_s=float(v) if np.isfinite(v) else '',
                         accepted_depth_rows=int(n))
                    for x, v, n in zip(get('profile_x_mm'), velocity, count))
    return rows


def load_presentation_inputs(path):
    path = Path(path)
    with np.load(path) as saved:
        data = {key: saved[key] for key in saved.files}
    required = [f'{prefix}__{key}' for prefix in ('synthetic', 'mbtrace')
                for key in ('profile_phase', 'profile_pd')]
    if not all(key in data for key in required):
        with np.load(path.with_name('color_doppler_inputs.npz')) as extra:
            for prefix in ('synthetic', 'mbtrace'):
                for key in ('profile_x_mm', 'profile_z_mm'):
                    np.testing.assert_array_equal(data[f'{prefix}__{key}'], extra[f'{prefix}__{key}'])
            data.update({key: extra[key] for key in required})
    return data


def write_conventional_profiles(data, out, reference=None):
    rows = conventional_profile_rows(data)
    if reference is not None:
        saved = read_csv(reference)
        assert len(saved) == len(rows)
        for actual, expected in zip(rows, saved):
            assert actual['dataset'] == expected['dataset']
            assert actual['accepted_depth_rows'] == int(expected['accepted_depth_rows'])
            np.testing.assert_allclose(actual['x_mm'], float(expected['x_mm']), atol=1e-12, rtol=0)
            assert (actual['velocity_mm_s'] == '') == (expected['velocity_mm_s'] == '')
            if expected['velocity_mm_s'] != '':
                np.testing.assert_allclose(actual['velocity_mm_s'], float(expected['velocity_mm_s']), atol=1e-6, rtol=0)
    with (Path(out) / 'color_doppler_profiles.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    return {'profile_rows': len(rows), 'reference_matches': reference is not None,
            'finite_velocity_samples': sum(r['velocity_mm_s'] != '' for r in rows)}


def steering(rows, gaps, out):
    rows = [r for r in rows if float(r["receive_c"]) == .32]
    grouped = {}
    for row in rows:
        grouped.setdefault((int(row["mouse"]), int(row["start_frame"])), []).append(row)
    assert len(grouped) == 8
    windows = []
    excluded = []
    for key, items in sorted(grouped.items()):
        narrow, wide = min(items, key=lambda r: float(r["angle_deg"])), max(items, key=lambda r: float(r["angle_deg"]))
        assert float(wide["angle_deg"]) == 11
        if not all(r[f"{m}_{metric}"].strip() for r in (narrow, wide)
                   for m in COLORS for metric in ("auc", "signed_cnr")):
            excluded.append(key)
            continue
        windows.append((key, narrow, wide))
    assert excluded == [(43, 120000)] and len(windows) == 7
    gap_rows = {(int(r["mouse"]), int(r["start_frame"])): r for r in gaps if float(r["receive_c"]) == .32}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), sharex=True)
    for j, (key, narrow, wide) in enumerate(windows):
        for method in COLORS:
            dx = {"rx": -.055, "ang": 0, "angcal": .055}[method]
            xx = np.array([j - .18 + dx, j + .18 + dx])
            for col, metric in enumerate(("signed_cnr", "auc")):
                yy = [float(r[f"{method}_{metric}"]) for r in (narrow, wide)]
                axes[0, col].plot(xx, yy, color=COLORS[method], lw=.75, alpha=.9)
                for endpoint, fill in ((0, COLORS[method]), (1, "white")):
                    axes[0, col].plot(xx[endpoint], yy[endpoint], marker=MARKERS[method], ms=3.7,
                                      mfc=fill, mec=COLORS[method], mew=.8, linestyle="none")
                if method == "rx":
                    continue
                reduction = ((float(narrow[f"rx_{metric}"]) - yy[0])
                             - (float(wide[f"rx_{metric}"]) - yy[1]))
                np.testing.assert_allclose(reduction, float(gap_rows[key][f"{method}_{metric}_gap_reduction"]), atol=1e-7)
                axes[1, col].plot(j + dx * 2, reduction, marker=MARKERS[method], ms=4.5,
                                  color=COLORS[method], linestyle="none")
    titles = ("(a) Signed CNR", "(b) ROC AUC",
              "(c) Signed-CNR gap change", "(d) AUC gap change")
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=8)
        ax.set_xlim(-.65, 6.65)
        ax.axvline(2.5, color=".75", lw=.65)
        ax.grid(axis="y", color=".9", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(7))
        ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("Signed CNR")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_ylabel("AUC of |UPM|")
    axes[0, 1].axhline(.5, color=".4", ls="--", lw=.75)
    axes[0, 1].set_ylim(.33, .56)
    for ax in axes[1]:
        ax.axhline(0, color=".4", ls="--", lw=.75)
        ax.set_ylabel("Receive-minus-angle gap reduction")
        ax.set_xticklabels(("1", "2*", "3", "1", "2*", "3", "4"))
        ax.text(1, -.25, "Mouse 43\n3/4 windows", transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5)
        ax.text(4.5, -.25, "Mouse 45\n4/4 windows", transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5)
    legend = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], ls="-", label=LABELS[m], ms=4) for m in COLORS]
    fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.52, 1.015))
    fig.text(.52, .935, r"Score values: filled = narrowest pair; open = $\pm11^\circ$", ha="center", fontsize=8)
    fig.subplots_adjust(left=.10, right=.99, top=.86, bottom=.14, hspace=.33, wspace=.34)
    save(fig, out, "fig_steering_span_paper")
    return {"scoreable_windows": len(windows), "excluded_window": excluded[0],
            "angle_auc_decreases": sum(float(w[f"ang_auc"]) < float(n[f"ang_auc"]) for _, n, w in windows),
            "calibrated_auc_decreases": sum(float(w[f"angcal_auc"]) < float(n[f"angcal_auc"]) for _, n, w in windows)}


def imshow(ax, data, x, z, **kwargs):
    return ax.imshow(data.T, extent=(x[0], x[-1], z[-1], z[0]), interpolation="nearest", aspect="auto", **kwargs)


def invivo(data, rows, out):
    get = lambda name: data[f"example__{name}"]
    x, z = get("map_x_mm"), get("map_z_mm")
    pd_db, phase = db_power(data["reference__map_pd"]), data["reference__map_phase"]
    row = next(r for r in rows if int(r["mouse"]) == 43 and int(r["start_frame"]) == 60000
               and float(r["receive_c"]) == .32 and float(r["angle_deg"]) == 11)
    maps = {m: get(f"map_upm_{m}_{c}") for m, c in (("rx", "0.32"), ("ang", "0.1725"), ("angcal", "0.1725"))}
    values = {m: scores(a, pd_db, phase) for m, a in maps.items()}
    for method in maps:
        for metric in ("auc", "signed_cnr"):
            np.testing.assert_allclose(values[method][metric], float(row[f"{method}_{metric}"]), atol=2e-6)
    n_pairs = float(get("n_pairs"))
    display = {m: -a / (2 * np.pi * n_pairs) for m, a in maps.items()}
    lim = float(np.quantile(np.concatenate([np.abs(a).ravel() for a in display.values()]), .995))
    # Round upward to a legible shared limit; keep every UPM panel unmasked.
    lim = np.ceil(lim * 100) / 100
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True, sharey=True)
    cfi_mask = db_power(get("map_pd")) > -25
    velocity = np.where(cfi_mask, get("map_phase") * get("velocity_scale"), np.nan)
    velocity_limit = float(np.pi * get("velocity_scale"))
    image = imshow(axes[0, 0], velocity, x, z, cmap="RdBu_r", vmin=-velocity_limit, vmax=velocity_limit)
    axes[0, 0].set_title("(a) Conventional color Doppler", fontsize=8.5, loc="left", pad=12)
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    cax = inset_axes(axes[0, 0], width="3%", height="100%", loc="lower left",
                     bbox_to_anchor=(1.02, 0, 1, 1), bbox_transform=axes[0, 0].transAxes, borderpad=0)
    fig.colorbar(image, cax=cax).set_label("Velocity (mm/s)", fontsize=8)
    cax.tick_params(labelsize=7)
    for letter, ax, method in zip(("b", "c", "d"), (axes[0, 1], axes[1, 0], axes[1, 1]), maps):
        image = imshow(ax, display[method], x, z, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"({letter}) {LABELS[method]}\nCNR {values[method]['signed_cnr']:.3f}; AUC {values[method]['auc']:.3f}",
                     fontsize=8.5, loc="left", pad=8)
    for ax in axes.flat:
        ax.set_xlabel("Lateral position (mm)", fontsize=8)
        ax.set_ylabel("Depth (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xticks((-8, -4, 0, 4, 8))
        ax.set_yticks((3, 6, 9, 11))
    fig.subplots_adjust(left=.075, right=.875, bottom=.10, top=.86, wspace=.48, hspace=.58)
    cax = fig.add_axes((.91, .13, .015, .68))
    fig.colorbar(image, cax=cax).set_label("Normalized signed\nUPM response (+ toward probe)", fontsize=8)
    cax.tick_params(labelsize=7)
    save(fig, out, "fig_ulm43_matched_maps")
    with (out / "ulm43_example_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "signed_cnr", "auc"))
        writer.writeheader()
        writer.writerows(dict(method=m, **v) for m, v in values.items())
    return {"mouse": 43, "start_frame": 60000, "frames": 1200, "angles_deg": [-11, 0, 11],
            "receive_c": .32, "angle_c": .1725, "flow_pixels": int((pd_db > -20).sum()),
            "background_pixels": int((pd_db < -35).sum()), "shared_display_limit": lim,
            "cfi_transmits_deg": [-11, 0, 11], "cfi_pd_threshold_db": -25,
            "cfi_velocity_limit_mm_s": velocity_limit, "cfi_display_pixels": int(cfi_mask.sum()), "metrics": values}


def mbtrace(data, out, profile_reference=None):
    get = lambda name: data[f"mbtrace__{name}"]
    x, z = get("map_x_mm"), get("map_z_mm")
    pd_db = db_power(get("map_pd"))
    velocity = np.where(pd_db > -25, get("map_phase") * get("velocity_scale"), np.nan)
    pairs = float(get("n_pairs"))
    display = {m: -get(f"map_upm_{m}_{c}") / (2 * np.pi * pairs)
               for m, c in (("rx", "0.32"), ("ang", "0.0526"))}
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(3, 3, height_ratios=(2, .28, 1), hspace=.30, wspace=.40)
    titles = ("(a) Conventional color Doppler", "(b) Receive UPM", "(c) Angle-UPM")
    for j, (array, title) in enumerate(zip((velocity, display['rx'], display['ang']), titles)):
        ax = fig.add_subplot(grid[0, j])
        lim = float(np.nanpercentile(np.abs(array), 99 if j == 0 else 99.5))
        image = imshow(ax, array, x, z, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Lateral position (mm)")
        if j == 0:
            ax.set_ylabel("Depth (mm)")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=7)
        bar = fig.colorbar(image, ax=ax, fraction=.05, pad=.035)
        bar.set_label("Velocity (mm/s)" if j == 0 else "Normalized signed\nUPM response", fontsize=7)
        bar.ax.tick_params(labelsize=6.5)
    legend_ax = fig.add_subplot(grid[1, :])
    ax = fig.add_subplot(grid[2, :])
    profiles = []
    for method, c in (("rx", "0.32"), ("ang", "0.0526"), ("angcal", "0.0526")):
        profile = -get(f"profile_upm_{method}_{c}").astype(float).mean(axis=1) / (2 * np.pi * pairs)
        profiles.append(profile)
        ax.plot(get("profile_x_mm")[::3], profile[::3], color=COLORS[method], lw=.8,
                ls="--" if method == "angcal" else "-", label=LABELS[method])
    if profile_reference is not None:
        ref = np.genfromtxt(profile_reference, names=True)
        np.testing.assert_allclose(get("profile_x_mm")[::3], ref["x"], atol=6e-7)
        for profile, column in zip(profiles, ("rx", "ang", "cal")):
            np.testing.assert_allclose(profile[::3], ref[column], atol=6e-7)
    ax.set(xlabel="Lateral position (mm)", ylabel="Normalized signed\nUPM response", xlim=(x[0], x[-1]))
    ax.set_title(f"(d) Three-row mean at depth {get('profile_z_mm').mean():.2f} mm", fontsize=8.5, loc="left")
    cfi_check = add_conventional_profile(ax, data, 'mbtrace', stride=3, legend_ax=legend_ax)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.08, right=.90, top=.94, bottom=.10)
    save(fig, out, "fig_mbtrace_matched")
    return {"frames": 400, "n_pairs": pairs, "profile_depths_mm": get("profile_z_mm").tolist(),
            "profile_matches_saved_table": profile_reference is not None, "conventional_profile": cfi_check}


def synthetic(data, out):
    get = lambda name: data[f"synthetic__{name}"]
    x, z = get("map_x_mm"), get("map_z_mm")
    pd_db = db_power(get("map_pd"))
    vel = get("map_phase") * get("velocity_scale")
    vel = np.where(pd_db > -25, vel, np.nan)
    pairs = float(get("n_pairs"))
    rx = -get("map_upm_rx_0.32") / (2 * np.pi * pairs)
    ang = -get("map_upm_ang_0.0526") / (2 * np.pi * pairs)
    lim = np.ceil(max(np.abs(rx).max(), np.abs(ang).max()) * 10) / 10
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(3, 3, height_ratios=(2.0, .28, 1), hspace=.30, wspace=.40)
    axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    for j, (ax, array, title) in enumerate(zip(axes, (vel, rx, ang),
            ("(a) Conventional color Doppler", "(b) Receive UPM", "(c) Angle-UPM"))):
        vmax = 10 if j == 0 else lim
        image = imshow(ax, array, x, z, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.contour(x, z, pd_db.T, levels=(-20,), colors=".2", linewidths=.45, linestyles="dotted")
        ax.axhline(float(get("profile_z_mm").mean()), color=".35", lw=.55, ls="--")
        ax.set(title=title, xlabel="Lateral position (mm)", ylabel="Depth (mm)")
        if j:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        ax.title.set_fontsize(8)
        ax.tick_params(labelsize=7)
        bar = fig.colorbar(image, ax=ax, fraction=.05, pad=.035)
        bar.set_label("Velocity (mm/s)" if j == 0 else "Normalized signed\nUPM response", fontsize=7)
        bar.ax.tick_params(labelsize=6.5)
    legend_ax = fig.add_subplot(grid[1, :])
    ax = fig.add_subplot(grid[2, :])
    for method, c in (("rx", "0.32"), ("ang", "0.0526")):
        profile = -get(f"profile_upm_{method}_{c}").mean(axis=1) / (2 * np.pi * pairs)
        ax.plot(get("profile_x_mm"), profile, color=COLORS[method], lw=.75, label=LABELS[method])
    for target in (-.8, .4, 1.2, 1.32):
        ax.axvline(target, color=".65", lw=.55, ls=":")
    ax.axhline(0, color=".45", lw=.55)
    ax.set(xlim=(x[0], x[-1]), xlabel="Lateral position (mm)", ylabel="Normalized signed\nUPM response")
    ax.set_title("(d) Three-row mean at depth 11.00 mm", fontsize=8.5, loc="left")
    cfi_check = add_conventional_profile(ax, data, 'synthetic', legend_ax=legend_ax)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.08, right=.90, top=.94, bottom=.10)
    save(fig, out, "fig_synthetic_direction")
    return {"receive_c": .32, "angle_c": .0526, "n_pairs": pairs,
            "shared_upm_limit": float(lim), "profile_depths_mm": get("profile_z_mm").tolist(),
            "conventional_profile": cfi_check}


def noise(rows, out):
    domains = ("Receive", "Angle +/-4 deg", "Angle +/-11 deg", "Angle +/-18 deg")
    colors = (COLORS["rx"], COLORS["ang"], COLORS["angcal"], "#3E775E")
    labels = ("Receive UPM", r"Angle-UPM $\pm4^\circ$", r"Angle-UPM $\pm11^\circ$", r"Angle-UPM $\pm18^\circ$")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    keys = ("center_correct", "off_gate_any", "width_at_p_correct_half_um")
    titles = ("(a) Correct response near target", "(b) Response outside target region", "(c) Width above 50% correct")
    at_30 = {}
    for domain, color, label in zip(domains, colors, labels):
        subset = sorted((r for r in rows if r["domain"] == domain), key=lambda r: float(r["compound_reference_snr_db"]))
        snr = [float(r["compound_reference_snr_db"]) for r in subset]
        assert len(subset) == 12
        for ax, key in zip(axes, keys):
            vals = [float(r[key]) if r[key] else np.nan for r in subset]
            ax.plot(snr, vals, color=color, marker="o", ms=2.5, lw=1, label=label)
        at_30[domain] = next({k: (float(r[k]) if r[k] else None) for k in keys} for r in subset if float(r["compound_reference_snr_db"]) == 30)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Reference SNR (dB)", fontsize=8)
        ax.set_xticks((0, 20, 40, 60))
        ax.tick_params(labelsize=7)
        ax.grid(color=".9", lw=.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(30, color=".6", lw=.65, ls=":")
    axes[0].set_ylabel("Correct-direction\nresponse probability", fontsize=8)
    axes[1].set_ylabel("Probability of\nnonzero response", fontsize=8)
    axes[2].set_ylabel(r"Width at P(correct) > 0.5 ($\mu$m)", fontsize=8)
    axes[0].axhline(.5, color=".4", lw=.65, ls="--")
    axes[2].axhline(float(rows[0]["noiseless_width_um"]), color=".4", lw=.65, ls="--")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               fontsize=7.7, bbox_to_anchor=(.51, 1.06))
    fig.subplots_adjust(left=.075, right=.995, bottom=.18, top=.76, wspace=.50)
    save(fig, out, "fig_noise_matched_width")
    return at_30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--results", type=Path)
    group.add_argument("--inputs", type=Path)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--mbtrace-profile", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    if args.results:
        data = collect(args.results, args.out / "presentation_inputs.npz")
    else:
        data = load_presentation_inputs(args.inputs)
    rows = read_csv(args.scores)
    report = {"steering": steering(rows, read_csv(args.gaps), args.out),
              "invivo": invivo(data, rows, args.out),
              "synthetic": synthetic(data, args.out),
              "mbtrace": mbtrace(data, args.out, args.mbtrace_profile),
              "noise_at_30_db": noise(read_csv(args.noise), args.out)}
    report['conventional_profiles'] = write_conventional_profiles(data, args.out)
    (args.out / "figure_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
