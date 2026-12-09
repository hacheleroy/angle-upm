"""Regenerate data/fig_*.dat for the Angle-UPM paper (narrowband point-target model)."""
"""Generate pgfplots data for the Angle-UPM paper draft (narrowband point-target model)."""
import os
import argparse
import json
from pathlib import Path

import numpy as np

C0 = 1540.0
F0 = 31.25e6
K0 = 2 * np.pi * F0 / C0
CDC = 0.32
FR = 896.0
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
OUT = str(parser.parse_args().out)
os.makedirs(OUT, exist_ok=True)


def upm_pair(f1, f2):
    (S0, S1, S2), (T0, T1, T2) = f1, f2
    P1 = np.angle(S1 * np.conj(-T2)); P2 = np.angle(S2 * np.conj(-T1))
    P3 = np.angle(S1 * np.conj(T0)); P4 = np.angle(S2 * np.conj(-T0))
    return (P3 + P4) - (P1 + P2)


def nsi(U, Z, c=CDC):
    return Z, Z + c * U, -Z + c * U


def angle_UZ(dx, th_deg, amp=None, ph=None, shift=0.0, dz=0.0):
    th = np.deg2rad(np.asarray(th_deg, float))
    amp = np.ones_like(th) if amp is None else amp
    ph = np.zeros_like(th) if ph is None else ph
    B = (amp * np.exp(1j * ph) * np.exp(-1j * K0 * (dx[:, None] - shift) * np.sin(th))
         * np.exp(1j * K0 * dz * (1 + np.cos(th))))
    return B.sum(1), (B * np.sign(th)).sum(1)


# receive aperture: 96 elements, 53.1 um pitch (~5.1 mm), focus depth 5.1 mm -> F# = 1
NE, PITCH = 96, 13.6e-3 / 256
XN = (np.arange(NE) - (NE - 1) / 2) * PITCH
ZF = NE * PITCH  # F# = 1
SA = XN / np.sqrt(XN ** 2 + ZF ** 2)


def rx_UZ(dx, shift=0.0, dz=0.0):
    B = np.exp(-1j * K0 * (dx[:, None] - shift) * SA) * np.exp(1j * 2 * K0 * dz)
    return B.sum(1), (B * np.sign(XN)).sum(1)


SEQ = {
    "rx": ("Receive, F\\#1", None),
    "a18": ("$\\pm18^\\circ$, 9 angles", np.linspace(-18, 18, 9)),
    "a14": ("$\\pm14^\\circ$, 15 angles", np.linspace(-14, 14, 15)),
    "a4": ("$\\pm4^\\circ$, 9 angles", np.linspace(-4, 4, 9)),
}


def sigma(key):
    if key == "rx":
        return np.mean(np.abs(SA))
    th = np.deg2rad(SEQ[key][1])
    return np.mean(np.abs(np.sin(th)))


def mean_doppler_factor(key):
    if key == "rx":
        return 2.0
    return np.mean(1 + np.cos(np.deg2rad(SEQ[key][1])))


def support(dx, P):
    on = np.abs(P) > np.pi
    return (dx[on].min(), dx[on].max()) if on.any() else (np.nan, np.nan)


def fields_pair(key, dx, dz, shift=0.0, **kw):
    if key == "rx":
        return nsi(*rx_UZ(dx)), nsi(*rx_UZ(dx, shift=shift, dz=dz))
    th = SEQ[key][1]
    return nsi(*angle_UZ(dx, th, **kw)), nsi(*angle_UZ(dx, th, shift=shift, dz=dz, **kw))


dx = np.linspace(-80e-6, 80e-6, 32000)
summary = {}

# ---- Fig 1a: tan(eps) curves ----
xs = np.linspace(-15e-6, 15e-6, 61)
xs = xs[np.abs(xs) > 1e-12]
with open(f"{OUT}/tan_eps.dat", "w") as f:
    f.write("x rx a18\n")
    Ur, Zr = rx_UZ(xs)
    Ua, Za = angle_UZ(xs, SEQ["a18"][1])
    for x, r, a in zip(xs, np.abs(Zr) / (CDC * np.abs(Ur)), np.abs(Za) / (CDC * np.abs(Ua))):
        f.write(f"{x*1e6:.3f} {r:.5f} {a:.5f}\n")
thr = {}
for v in (1, 2, 3):
    dz = v * 1e-3 / FR
    thr[v] = {k: np.tan(K0 * dz * mean_doppler_factor(k) / 2) for k in ("rx", "a18")}
summary["thresholds"] = thr

# ---- Fig 1b,c: gates ----
for key in ("a18", "rx"):
    with open(f"{OUT}/gate_{key}.dat", "w") as f:
        f.write("v l r\n")
        for v in (1, 2, 3):
            f1, f2 = fields_pair(key, dx, v * 1e-3 / FR)
            P = upm_pair(f1, f2)
            l, r = support(dx, P)
            lvl = np.unique(np.round(P[np.abs(P) > 1e-6] / (2 * np.pi), 3))
            f.write(f"{v} {l*1e6:.3f} {r*1e6:.3f}\n")
            summary[f"gate_{key}_{v}"] = ((r - l) * 1e6, lvl)

# ---- Fig 2: width vs velocity ----
vs_sim = np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
vs_th = np.linspace(0.1, 4.2, 42)
with open(f"{OUT}/width_sim.dat", "w") as fs, open(f"{OUT}/width_th.dat", "w") as ft:
    fs.write("v " + " ".join(SEQ) + "\n")
    ft.write("v " + " ".join(SEQ) + "\n")
    for v in vs_sim:
        row = []
        for key in SEQ:
            f1, f2 = fields_pair(key, dx if key != "a4" else np.linspace(-200e-6, 200e-6, 40000), v * 1e-3 / FR)
            xx = dx if key != "a4" else np.linspace(-200e-6, 200e-6, 40000)
            l, r = support(xx, upm_pair(f1, f2))
            row.append((r - l) * 1e6)
        fs.write(f"{v} " + " ".join(f"{w:.3f}" for w in row) + "\n")
    for v in vs_th:
        dz = v * 1e-3 / FR
        row = [2 * CDC * np.tan(K0 * dz * mean_doppler_factor(k) / 2) / (K0 * sigma(k)) * 1e6 for k in SEQ]
        ft.write(f"{v:.3f} " + " ".join(f"{w:.3f}" for w in row) + "\n")

# ---- Fig 3a: antisymmetric phase error ----
th = SEQ["a18"][1]
sig_nb = np.mean(np.abs(np.sin(np.deg2rad(th[th != 0]))))
with open(f"{OUT}/shift_phase.dat", "w") as f:
    f.write("d sim pred\n")
    for d in np.arange(0, 11, 1.0):
        ph = np.deg2rad(d) * np.sign(th)
        f1, f2 = fields_pair("a18", dx, 2e-3 / FR, ph=ph)
        l, r = support(dx, upm_pair(f1, f2))
        f.write(f"{d:.0f} {(l+r)/2*1e6:.3f} {np.deg2rad(d)/(K0*sig_nb)*1e6:.3f}\n")

# ---- Fig 3b: lateral motion ----
with open(f"{OUT}/shift_lateral.dat", "w") as f:
    f.write("vx centre lo hi pred\n")
    for vx in np.arange(0, 11, 1.0):
        f1, f2 = fields_pair("a18", dx, 2e-3 / FR, shift=vx * 1e-3 / FR)
        l, r = support(dx, upm_pair(f1, f2))
        f.write(f"{vx:.0f} {(l+r)/2*1e6:.3f} {l*1e6:.3f} {r*1e6:.3f} {vx*1e-3/FR/2*1e6:.3f}\n")
    # pure lateral motion
    f1, f2 = fields_pair("a18", dx, 0.0, shift=10e-3 / FR)
    P = upm_pair(f1, f2)
    summary["pure_lateral_max_abs"] = np.abs(P).max()

# ---- Fig 3c: amplitude imbalance ----
with open(f"{OUT}/imbalance.dat", "w") as f:
    f.write("g width level\n")
    for g in np.arange(0, 0.21, 0.02):
        amp = np.where(th > 0, 1 + g, np.where(th < 0, 1 - g, 1.0))
        f1, f2 = fields_pair("a18", dx, 2e-3 / FR, amp=amp)
        P = upm_pair(f1, f2)
        l, r = support(dx, P)
        lvl = np.abs(P[np.argmin(np.abs(dx - 1e-7))]) / (2 * np.pi)
        f.write(f"{g:.2f} {(r-l)*1e6:.3f} {lvl:.3f}\n")

# ---- table: sigma, widths, equivalent c ----
summary["sigma"] = {k: sigma(k) for k in SEQ}
summary["W2"] = {k: 2 * CDC * np.tan(K0 * 2e-3 / FR * mean_doppler_factor(k) / 2) / (K0 * sigma(k)) * 1e6 for k in SEQ}
summary["c_equiv"] = {k: CDC * sigma(k) / sigma("rx") for k in SEQ}
summary["vnyq_half"] = np.pi / 2 * FR / (2 * K0) * 1e3
summary["sig_nb_a18"] = sig_nb

# ---- joint null check (receive + angle) ----
xs2 = np.linspace(-20e-6, 20e-6, 8000)
thr18 = np.deg2rad(th)
ph_tot = np.sin(thr18)[None, :, None] + SA[None, None, :]
w = (np.sign(thr18)[:, None] + np.sign(XN)[None, :])
B1 = np.exp(-1j * K0 * xs2[:, None, None] * ph_tot)
dz = 2e-3 / FR
dop = np.exp(1j * K0 * dz * (1 + np.cos(thr18)))[None, :, None]
U1, Z1 = B1.sum((1, 2)), (B1 * w).sum((1, 2))
B2 = B1 * dop
U2, Z2 = B2.sum((1, 2)), (B2 * w).sum((1, 2))
l, r = support(xs2, upm_pair(nsi(U1, Z1), nsi(U2, Z2)))
pred = 2 * CDC * np.tan(K0 * dz * mean_doppler_factor("a18") / 2) / (K0 * (sigma("rx") + sigma("a18"))) * 1e6
summary["joint"] = ((r - l) * 1e6, pred)

for k, v in summary.items():
    print(k, v)


# ---- Fig 3c: imbalance profiles (every second sample of a 281-point grid) ----
x = np.linspace(-7e-6, 7e-6, 281) + 1e-9
prof = {}
for g in (0.0, 0.05, 0.10):
    amp = np.where(th > 0, 1 + g, np.where(th < 0, 1 - g, 1.0))
    f1, f2 = fields_pair("a18", x, 2e-3 / FR, amp=amp)
    prof[g] = upm_pair(f1, f2) / (2 * np.pi)
with open(f"{OUT}/imb_profile.dat", "w") as f:
    f.write("x g0 g05 g10\n")
    for i in range(0, len(x), 4):
        f.write(f"{x[i]*1e6:.3f} {prof[0.0][i]:.4f} {prof[0.05][i]:.4f} {prof[0.10][i]:.4f}\n")

# ---- thin and rename to the files read by main.tex (data/fig_*.dat) ----
def thin(name, keep):
    L = open(f"{OUT}/{name}").read().strip().split("\n")
    return "\n".join([L[0]] + [r for i, r in enumerate(L[1:]) if keep(i, r)]) + "\n"

final = {
    "fig_taneps.dat": thin("tan_eps.dat", lambda i, r: abs(float(r.split()[0])) % 1 == 0 or abs(float(r.split()[0])) == 0.5),
    "fig_width_sim.dat": open(f"{OUT}/width_sim.dat").read(),
    "fig_width_th.dat": thin("width_th.dat", lambda i, r: i % 2 == 0),
    "fig_shift_phase.dat": open(f"{OUT}/shift_phase.dat").read(),
    "fig_shift_lateral.dat": open(f"{OUT}/shift_lateral.dat").read(),
    "fig_imb_profile.dat": open(f"{OUT}/imb_profile.dat").read(),
}
for name, txt in final.items():
    open(f"{OUT}/{name}", "w").write(txt)
for name in ("tan_eps.dat", "width_sim.dat", "width_th.dat", "shift_phase.dat", "shift_lateral.dat",
             "imb_profile.dat", "imbalance.dat"):
    os.remove(f"{OUT}/{name}")
print("wrote", sorted(final))
with open(f"{OUT}/model_summary.json", "w") as handle:
    json.dump(summary, handle, indent=2, default=lambda value: value.tolist())
