"""Rebuild all manuscript figures on CPU from the bundled derived inputs.

The theory tables are recalculated from the point-target model. Experimental
figures are redrawn from saved derived maps; raw-data reconstruction commands
and their acquisition settings are documented separately in REPRODUCE.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import prepare_submission_figures as plots
import plot_simus_validation as simus_plots
import plot_mouse_accumulation as accumulation_plots
import analyze_simus_sensitivity as sensitivity_analysis
import analyze_simus_froc as froc_analysis
import plot_simus_froc as froc_plots
import plot_gate_noise as gate_noise_plots
import score_simus_scene as scene_analysis
import analyze_sampling_roi as roi_analysis
from angle_upm.core import upm_phase_sums

THEORY_COLORS = {"rx": "#1F4E79", "a18": "#C0504D", "a14": "#E69F00", "a4": "#6B8E23"}
THEORY_LABELS = {"rx": "Receive, F#1", "a18": r"$\pm18^\circ$, 9 angles",
                 "a14": r"$\pm14^\circ$, 15 angles", "a4": r"$\pm4^\circ$, 9 angles"}


def table(folder, name):
    return np.genfromtxt(folder / name, names=True)


def style(axes):
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)


def listing(out):
    source = (ROOT / "paper/upm_listing.py").read_text()
    rng = np.random.default_rng(20261209)
    B = rng.standard_normal((7, 3, 4, 5)) + 1j * rng.standard_normal((7, 3, 4, 5))
    namespace = {"np": np, "B": B, "theta": np.array([-11., 0., 11.]), "c": .1}
    exec(compile(source, "paper/upm_listing.py", "exec"), namespace)
    expected = upm_phase_sums(namespace["U"].transpose(1, 2, 0),
                              namespace["Z"].transpose(1, 2, 0), .1)["UPM"]
    np.testing.assert_allclose(namespace["P_upm"], expected, atol=1e-12)
    fig = plt.figure(figsize=(7.2, 1.85))
    fig.text(.015, .98, source.rstrip(), va="top", family="DejaVu Sans Mono", fontsize=7.7, linespacing=1.15)
    plots.save(fig, out, "fig01_listing")
    return {"listing_matches_core": True}


def theory(folder, out):
    summary = json.loads((folder / "model_summary.json").read_text())
    d = table(folder, "fig_taneps.dat")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for key, line in (("a18", "-"), ("rx", "--")):
        axes[0].plot(d["x"], d[key], line, color=THEORY_COLORS[key], lw=1.2, label=THEORY_LABELS[key])
    for velocity in (1, 2, 3):
        threshold = summary["thresholds"][str(velocity)]["a18"]
        axes[0].axhline(threshold, color=".6", ls=":", lw=.6)
        axes[0].text(14.7, threshold + .012, f"{velocity} mm/s", color=".45", ha="right", fontsize=7)
        for key, shift in (("a18", .08), ("rx", -.08)):
            width = summary[f"gate_{key}_{velocity}"][0]
            axes[1].plot([-width / 2, width / 2], [velocity + shift] * 2, color=THEORY_COLORS[key], lw=3)
    axes[0].set(xlabel=r"$\Delta x$ ($\mu$m)", ylabel=r"$\tan\varepsilon=|Z|/(c|U|)$", xlim=(-15, 15), ylim=(0, 1.2))
    axes[1].set(xlabel=r"$\Delta x$ ($\mu$m)", ylabel=r"$v_z$ (mm/s)", xlim=(-8, 8), ylim=(.4, 4.3), yticks=(1, 2, 3))
    axes[0].set_title("(a) Phase parameter", loc="left", fontsize=9)
    axes[1].set_title(r"(b) Nonzero response region, $P_{\rm UPM}=-2\pi$", loc="left", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper center", frameon=False)
    handles = [Line2D([], [], color=THEORY_COLORS[k], lw=3, label=THEORY_LABELS[k]) for k in ("a18", "rx")]
    axes[1].legend(handles=handles, fontsize=7, frameon=False, loc="upper right")
    style(axes)
    fig.subplots_adjust(left=.085, right=.99, bottom=.20, top=.88, wspace=.35)
    plots.save(fig, out, "fig02_gate")

    theory_data, simulation = table(folder, "fig_width_th.dat"), table(folder, "fig_width_sim.dat")
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for key, marker in zip(THEORY_COLORS, ("o", "s", "^", "D")):
        ax.plot(theory_data["v"], theory_data[key], color=THEORY_COLORS[key], lw=1.2, label=THEORY_LABELS[key])
        ax.plot(simulation["v"], simulation[key], ls="none", marker=marker, ms=4, mfc="white", color=THEORY_COLORS[key])
    ax.set(xlabel=r"$v_z$ (mm/s)", ylabel=r"Lateral response width $W$ ($\mu$m)", yscale="log", xlim=(0, 4.3), ylim=(.5, 120))
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    style([ax])
    fig.tight_layout()
    plots.save(fig, out, "fig03_width")

    phase, lateral, imbalance = [table(folder, file) for file in ("fig_shift_phase.dat", "fig_shift_lateral.dat", "fig_imb_profile.dat")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    axes[0].plot(phase["d"], phase["pred"], color="black", lw=1, label="Eq. (S19)")
    axes[0].plot(phase["d"], phase["sim"], ls="none", marker="s", ms=3, color=THEORY_COLORS["a18"], label="Model")
    axes[0].set(xlabel=r"$\delta$ (deg)", ylabel=r"Response centre ($\mu$m)")
    axes[1].fill_between(lateral["vx"], lateral["lo"], lateral["hi"], color=THEORY_COLORS["a18"], alpha=.2)
    axes[1].plot(lateral["vx"], lateral["pred"], color="black", lw=1, label=r"$\delta x/2$")
    axes[1].plot(lateral["vx"], lateral["centre"], ls="none", marker="s", ms=3, color=THEORY_COLORS["a18"], label="Response centre")
    axes[1].set(xlabel=r"$v_x$ (mm/s)", ylabel=r"$\Delta x$ ($\mu$m)", ylim=(-6, 14))
    for column, color, label, line in (("g0", "black", "$g=0$", "-"), ("g05", THEORY_COLORS["a14"], "$g=0.05$", "-"),
                                        ("g10", THEORY_COLORS["a18"], "$g=0.10$", "--")):
        axes[2].plot(imbalance["x"], imbalance[column], color=color, label=label, lw=1, ls=line)
    axes[2].set(xlabel=r"$\Delta x$ ($\mu$m)", ylabel=r"$P_{\rm UPM}/2\pi$", ylim=(-2.3, .4))
    for ax, title in zip(axes, ("(a) Phase error", "(b) Lateral motion", "(c) Pair imbalance")):
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.legend(fontsize=6.5, frameon=False, loc="lower right" if ax is axes[2] else "upper left")
    style(axes)
    fig.subplots_adjust(left=.065, right=.995, bottom=.22, top=.87, wspace=.65)
    plots.save(fig, out, "fig04_robustness")
    return summary


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/paper_figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theory_dir = args.out / "theory_data"
    subprocess.run([sys.executable, str(ROOT / "paper/make_fig_data.py"), "--out", str(theory_dir)], check=True, stdout=subprocess.PIPE, text=True)
    for path in sorted((ROOT / "paper/data").glob("fig_*.dat")):
        expected, regenerated = table(path.parent, path.name), table(theory_dir, path.name)
        assert expected.dtype.names == regenerated.dtype.names
        for column in expected.dtype.names:
            np.testing.assert_allclose(regenerated[column], expected[column], rtol=0, atol=0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    listing_checks = listing(args.out)
    summary = theory(theory_dir, args.out)
    sensitivity_checks=sensitivity_analysis.write_analysis(ROOT/'reference_results/simus_sensitivity',
                                                         args.out/'simus_sensitivity',verify=True)
    froc_checks = froc_analysis.write_analysis(ROOT/'reference_results/simus_sensitivity',
                                             ROOT/'reference_results/simus_froc', verify=True)
    (args.out/'simus_froc').mkdir(exist_ok=True)
    (args.out/'simus_froc/simus_froc_table.tex').write_bytes(
        (ROOT/'reference_results/simus_froc/simus_froc_table.tex').read_bytes())
    data = plots.load_presentation_inputs(ROOT / "reference_results/presentation/presentation_inputs.npz")
    rows = plots.read_csv(ROOT / "reference_results/ulm_window_replication/fixed_mask_scores.csv")
    score_checks = {
        "gate_noise": gate_noise_plots.make_figure(theory_dir, ROOT / "reference_results/angle_upm_noise/noise_sweep.csv", args.out),
        "steering": plots.steering(rows, plots.read_csv(ROOT / "reference_results/ulm_window_replication/paired_gap_changes.csv"), args.out),
        "invivo": plots.invivo(data, rows, args.out),
        "synthetic": plots.synthetic(data, args.out),
        "mbtrace": plots.mbtrace(data, args.out, ROOT / "reference_results/mbtrace-matched-profile.dat"),
        "conventional_profiles": plots.write_conventional_profiles(data, args.out,
            ROOT / 'reference_results/presentation/color_doppler_profiles.csv'),
        "noise_at_30_db": plots.noise(plots.read_csv(ROOT / "reference_results/angle_upm_noise/noise_sweep.csv"), args.out),
        "simus_validation": simus_plots.make_figure(ROOT / 'reference_results/simus_validation',args.out),
        "mouse_accumulation": accumulation_plots.make_figure(ROOT / 'reference_results/mouse_accumulation',args.out),
        "simus_sensitivity": sensitivity_checks,
        "simus_froc": {"analysis": froc_checks, "figure": froc_plots.make_figure(ROOT/'reference_results/simus_froc',args.out)},
    }
    scene_reference=ROOT/'reference_results/simus_direction'
    scene=scene_analysis.write_analysis(scene_reference/'reconstruction_profiles.npz',
                                        scene_reference/'truth.json',args.out/'simus_direction')
    expected_scene=json.loads((scene_reference/'summary.json').read_text())
    assert scene['primary']==expected_scene['primary']
    score_checks['simus_direction']={'all_fixed_detector_scores_verified':True,
                                    'primary':scene['primary'],
                                    'RF_sha256':scene['truth']['RF_sha256']}
    sampling_reference=ROOT/'reference_results/sampling_profiles'
    subprocess.run([sys.executable,str(ROOT/'scripts/analyze_sampling_profiles.py'),
                    '--reference',str(sampling_reference),'--out',str(args.out/'sampling_profiles')],
                   check=True,stdout=subprocess.PIPE,text=True)
    assert json.loads((args.out/'sampling_profiles/summary.json').read_text())==json.loads((sampling_reference/'summary.json').read_text())
    score_checks['sampling_profiles']={'all_reference_scores_verified':True}
    score_checks['sampling_roi']=roi_analysis.write_analysis(ROOT/'reference_results/sampling_roi',
                                                            args.out/'sampling_roi',verify=True)
    sign_reference=ROOT/'reference_results/simus_sign_diagnostic'
    sign=json.loads((sign_reference/'summary.json').read_text())
    fine=[r for r in sign['rows'] if r['grid']=='fine' and r['group'] in ('isolated_A','isolated_B')]
    assert sign['fresh_mach_checked'] and sign['protocol']['acoustic_source']=='PyMUST SIMUS'
    assert len(fine)==24 and all(r['upm_sign']==r['expected_toward_positive_sign'] for r in fine)
    subprocess.run([sys.executable,str(ROOT/'scripts/diagnose_synthetic_sign.py'),
                    '--replot',str(sign_reference),'--out',str(args.out/'simus_sign_diagnostic')],
                   check=True,stdout=subprocess.PIPE,text=True)
    score_checks['simus_sign']={'isolated_target_configuration_checks':24,'all_fine_signs_correct':True,
                               'min_lateral_error_um':min(r['lateral_error_um'] for r in fine),
                               'max_lateral_error_um':max(r['lateral_error_um'] for r in fine)}
    names = ("fig02_gate", "fig03_width", "fig04_robustness", "fig_synthetic_direction", "fig_simus_validation", "fig_simus_froc",
             "fig_mbtrace_matched", "fig_steering_span_paper", "fig_ulm43_matched_maps", "fig_mouse_accumulation", "fig_noise_matched_width", "fig_gate_noise")
    report = {"figures": {str(i): {suffix: {"file": f"{name}.{suffix}", "sha256": sha256(args.out / f"{name}.{suffix}")}
                                          for suffix in ("pdf", "png")} for i, name in enumerate(names, 1)},
              "legacy_listing": {"checks": listing_checks, "files": {suffix: {"file": f"fig01_listing.{suffix}", "sha256": sha256(args.out / f"fig01_listing.{suffix}")} for suffix in ("pdf", "png")}}, "model_sigma": summary["sigma"], "score_checks": score_checks,
              "derived_inputs_sha256": sha256(ROOT / "reference_results/presentation/presentation_inputs.npz"),
              "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
              "source_tables": {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in (
                  ROOT / "reference_results/mbtrace-matched-profile.dat",
                  ROOT / "reference_results/ulm_window_replication/fixed_mask_scores.csv",
                  ROOT / "reference_results/ulm_window_replication/paired_gap_changes.csv",
                  ROOT / "reference_results/angle_upm_noise/noise_sweep.csv",
                  ROOT / "reference_results/angle_upm_noise/settings.json")}}
    for name in ('color_doppler_inputs.npz', 'color_doppler_profiles.csv', 'color_doppler_profile_sources.json'):
        path = ROOT / 'reference_results/presentation' / name
        report['source_tables'][path.relative_to(ROOT).as_posix()] = sha256(path)
    for directory in ('simus_validation', 'simus_sensitivity', 'simus_froc', 'existing_synthetic_truth', 'mouse_accumulation',
                      'simus_direction','simus_sign_diagnostic','sampling_profiles','sampling_roi'):
        for path in sorted((ROOT / 'reference_results' / directory).iterdir()):
            if path.is_file():
                report['source_tables'][path.relative_to(ROOT).as_posix()]=sha256(path)
    report['supporting_figures']={}
    for directory in ('sampling_profiles','sampling_roi','simus_sign_diagnostic'):
        report['supporting_figures'][directory]={p.relative_to(args.out).as_posix():sha256(p)
                                                for p in sorted((args.out/directory).iterdir())
                                                if p.suffix in ('.pdf','.png')}
    (args.out / "figure_manifest.json").write_text(json.dumps(report, indent=2) + "\n", newline='\n')
    print(f"Regenerated all {len(names)} current and historical figure assets in {args.out}")


if __name__ == "__main__":
    main()
