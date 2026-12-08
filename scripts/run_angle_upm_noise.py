"""Monte Carlo test of Angle-UPM with additive complex noise in beamformed looks."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.cwd() / "src"))
from angle_upm.core import upm_phase_sums
from angle_upm.model import C0, angle_UZ, gate_width_prediction, receive_UZ, sigma_angles


def central_width(x, response, level):
    center = len(x) // 2
    if response[center] <= level:
        return None
    a = b = center
    while a and response[a - 1] > level:
        a -= 1
    while b + 1 < len(x) and response[b + 1] > level:
        b += 1
    if a == 0 or b == len(x) - 1:
        return None
    left = np.interp(level, response[a-1:a+1], x[a-1:a+1])
    right = np.interp(level, response[b:b+2][::-1], x[b:b+2][::-1])
    return float(right - left)


def sample(u, z, phase, c, noise_u, noise_z, shared, trials, rng):
    expected, any_gate, wrong = (np.zeros(u.size, dtype=np.int64) for _ in range(3))
    temporal = np.exp(1j * np.array([0., phase]))
    for first in range(0, trials, 256):
        shape = (min(256, trials-first), u.size, 2)
        def normal():
            return (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)) / np.sqrt(2)
        n_u = normal()
        n_z = shared * n_u + np.sqrt(1 - shared**2) * normal()
        uu = u[None, :, None] * temporal + noise_u * n_u
        zz = z[None, :, None] * temporal + noise_z * n_z
        with np.errstate(invalid="raise"):
            gate = np.rint(-upm_phase_sums(uu, zz, c)["UPM"] / (2*np.pi))
        expected += np.count_nonzero(gate > 0, axis=0)
        any_gate += np.count_nonzero(gate != 0, axis=0)
        wrong += np.count_nonzero(gate < 0, axis=0)
    return np.stack([expected, any_gate, wrong]) / trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=8192)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.trials < 256:
        p.error("Use at least 256 trials.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    fc, frame_rate, vz = 31.25e6, 896., .002
    phase = 4*np.pi*fc*vz/(C0*frame_rate)
    n_el, aperture = 96, 96 * 13.6e-3 / 256
    receive_angles = np.rad2deg(np.arctan(np.linspace(-aperture/2, aperture/2, n_el)/aperture))
    sigma_rx = sigma_angles(receive_angles)
    gate_um = gate_width_prediction(.32, phase, fc, sigma_rx) * 1e6
    # Offset the sampling grid by half a step; the exact noiseless null has undefined phase.
    x_um = (np.arange(-140, 140) + .5) * gate_um / 40
    x = x_um * 1e-6
    center = len(x) // 2
    off_gate = np.abs(x_um) >= 2 * gate_um
    settings = [("Receive", receive_angles)] + [
        (f"Angle +/-{span} deg", np.linspace(-span, span, 9)) for span in (4, 11, 18)
    ]
    snrs = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60)
    rows, profiles = [], {}
    for domain, angles in settings:
        sigma = sigma_angles(angles)
        c = .32 * sigma / sigma_rx
        if domain == "Receive":
            u, z = receive_UZ(x, aperture, aperture, n_el, fc)
        else:
            u, z = angle_UZ(x, angles, fc)
        u, z = u/len(angles), z/len(angles)
        weights = np.sign(angles)
        # Equal effective compound-reference SNR. Derive joint U/Z noise from
        # the same independent complex perturbations of the input looks.
        rms = np.sqrt(np.mean(weights**2))
        shared = weights.mean() / rms
        pure = sample(u, z, phase, c, 0., 0., shared, 256, rng)
        measured = central_width(x_um, pure[0], .5)
        if measured is None or abs(measured/gate_um - 1) > .10:
            raise RuntimeError(f"{domain}: unexpected noiseless gate {measured} vs {gate_um}")
        for snr in snrs:
            noise = 10**(-snr/20)
            probs = sample(u, z, phase, c, noise, noise*rms, shared, args.trials, rng)
            noise_only = sample(np.zeros(1), np.zeros(1), phase, c, noise, noise*rms,
                                shared, args.trials, rng)
            width = central_width(x_um, probs[0], .5)
            rows.append(dict(domain=domain, compound_reference_snr_db=snr, c=c,
                             sigma=sigma, noiseless_width_um=measured, width_at_p_correct_half_um=width,
                             center_correct=probs[0,center], center_wrong=probs[2,center],
                             off_gate_any=float(probs[1,off_gate].mean()),
                             noise_only_any=noise_only[1,0]))
            profiles[f"{domain} {snr} dB"] = probs
        print(f"{domain}: c={c:.5f}, noiseless width {measured:.2f} um", flush=True)
    with (out/"noise_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"profiles.npz", x_um=x_um, **profiles)
    (out/"settings.json").write_text(json.dumps(dict(
        seed=args.seed, trials=args.trials, fc_hz=fc, frame_rate_hz=frame_rate, vz_m_s=vz,
        common_phase_rad=phase, matched_noiseless_width_um=gate_um,
        probability_channels=["correct_direction", "any_nonzero_gate", "wrong_direction"],
        model="Additive circular Gaussian beamformed-look noise, independent between looks and frames."
    ), indent=2)+"\n")

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    panels = (("center_correct", "Correct trigger near center"),
              ("off_gate_any", "Activation away from gate"),
              ("width_at_p_correct_half_um", "Width at 50% correct trigger (µm)"))
    for domain, _ in settings:
        select = [row for row in rows if row["domain"] == domain]
        for a, (key, title) in zip(ax, panels):
            a.plot(snrs, [np.nan if row[key] is None else row[key] for row in select],
                   marker=".", label=domain)
            a.set(title=title, xlabel="Compound-reference SNR (dB)")
            a.grid(alpha=.2)
    ax[0].legend(fontsize=7)
    fig.savefig(out/"noise_sweep.pdf")
    fig.savefig(out/"noise_sweep.png", dpi=200)
    plt.close(fig)
    print(f"Wrote noise sweep to {out}")


if __name__ == "__main__":
    main()
