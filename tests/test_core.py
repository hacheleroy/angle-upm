"""Unit tests for the UPM algebra (run with: python -m pytest -q)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from angle_upm.core import (angle_fields, closed_form_gate, sign_weights,  # noqa: E402
                            svd_temporal_projector, upm_phase_sums, upm_rs_convention)
from angle_upm.model import angle_UZ, gate_support, gate_width_prediction, pair_output, sigma_angles  # noqa: E402

RNG = np.random.default_rng(0)


def _cz(*shape):
    return RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)


def test_closed_form_quadrature_fields():
    n = 50_000
    a = RNG.uniform(0.05, 2, n) * RNG.choice([-1, 1], n)
    b = RNG.uniform(-3, 3, n)
    c = RNG.uniform(0.02, 0.5, n)
    phi0 = RNG.uniform(-np.pi, np.pi, n)
    dphi = RNG.uniform(-0.999 * np.pi, 0.999 * np.pi, n)
    U = a * np.exp(1j * phi0)
    Z = -1j * b * np.exp(1j * phi0)
    e = np.exp(1j * dphi)
    out = np.array([upm_phase_sums(np.array([U[i], U[i] * e[i]]), np.array([Z[i], Z[i] * e[i]]), c[i])["UPM"]
                    for i in range(2000)])
    eps = np.arctan(np.abs(b[:2000]) / (c[:2000] * np.abs(a[:2000])))
    assert np.allclose(out, closed_form_gate(eps, dphi[:2000]))


def test_general_identity():
    U, Z = _cz(5000, 2), _cz(5000, 2)
    c = 0.3
    P = upm_phase_sums(U, Z, c)["UPM"]
    ref = np.angle(1 - c ** 2 * (U[:, 1] / Z[:, 1]) ** 2)
    assert np.allclose(np.angle(np.exp(1j * (P - ref))), 0, atol=1e-9)


def test_conventions_agree_for_point_target_model_only():
    # point-target model (Z in quadrature with U, common inter-frame phase): identical outputs
    ph = RNG.uniform(-np.pi, np.pi, 500)
    U0 = RNG.uniform(0.1, 2, 500) * np.exp(1j * ph)
    Z0 = -1j * RNG.uniform(-3, 3, 500) * np.exp(1j * ph)
    dphi = RNG.uniform(-np.pi / 2, np.pi / 2, 500)
    U = np.stack([U0, U0 * np.exp(1j * dphi)], axis=1)
    Z = np.stack([Z0, Z0 * np.exp(1j * dphi)], axis=1)
    assert np.allclose(upm_phase_sums(U, Z, 0.2)["UPM"], upm_rs_convention(U, Z, 0.2))
    # generic fields: PreA terms are negatives of each other, PreB terms are not
    U, Z = _cz(200, 2), _cz(200, 2)
    arx = upm_phase_sums(U, Z, 0.2)
    assert not np.allclose(arx["UPM"], upm_rs_convention(U, Z, 0.2))


def test_listing_matches_core():
    theta = np.linspace(-18, 18, 9)
    B = _cz(6, 9, 3, 4)  # frames, angles, nz, nx
    c = 0.32
    v = np.sign(theta)
    U = B.sum(axis=1)
    Z = np.tensordot(B, v, axes=([1], [0]))
    S0, S1, S2 = Z, Z + c * U, -Z + c * U
    a, b = slice(0, -1), slice(1, None)
    P_listing = ((np.angle(S1[a] * np.conj(S0[b])).sum(0) + np.angle(S2[a] * np.conj(-S0[b])).sum(0))
                 - (np.angle(S1[a] * np.conj(-S2[b])).sum(0) + np.angle(S2[a] * np.conj(-S1[b])).sum(0)))
    Uc, Zc = angle_fields(B, theta, angle_axis=1)
    P_core = upm_phase_sums(Uc, Zc, c, time_axis=0)["UPM"]
    assert np.allclose(P_listing, P_core)


def test_sign_weights():
    assert np.array_equal(sign_weights([-4, -2, 0, 2, 4]), np.array([-1, -1, 0, 1, 1], np.float32))


def test_svd_projector_preserves_structure():
    U, Z = _cz(300, 40), _cz(300, 40)
    P = svd_temporal_projector(U, 3, 35)
    c = 0.1
    assert np.allclose((Z + c * U) @ P, Z @ P + c * (U @ P))
    assert np.allclose(P @ P, P, atol=1e-10)


def test_gate_width_law():
    f0, c, fr = 31.25e6, 0.32, 896.0
    th = np.linspace(-18, 18, 9)
    dx = np.linspace(-80e-6, 80e-6, 32000)
    k0 = 2 * np.pi * f0 / 1540.0
    dz = 2e-3 / fr
    U1, Z1 = angle_UZ(dx, th, f0)
    U2, Z2 = angle_UZ(dx, th, f0, dz=dz)
    lo, hi = gate_support(dx, pair_output(U1, Z1, U2, Z2, c))
    dphi = k0 * dz * np.mean(1 + np.cos(np.deg2rad(th)))
    w = gate_width_prediction(c, dphi, f0, sigma_angles(th))
    assert abs((hi - lo) - w) / w < 0.02
