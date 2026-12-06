"""F4 검증: 정답 파라미터로 만든 가상 데이터에서 그 값을 되찾는지 확인한다."""
import numpy as np

from mosfet.params import (body_effect_fit, doping_from_gamma, joint_series_resistance,
                           lambda_fit, series_resistance_fit)

VG = np.arange(-0.5, 4.0 + 1e-9, 0.02)


def linear_region_current(vg, vt, mu_cox, W, L, r_sd, vd=0.1):
    """R_tot = R_SD + 1/(μC_ox·W/L·V_ov) 로 만든 선형 영역 전류."""
    vov = np.maximum(vg - vt - vd / 2, 1e-3)
    return vd / (r_sd + 1 / (mu_cox * W / L * vov))


def test_series_resistance_recovered():
    i = linear_region_current(VG, 0.9, 2e-4, 10e-6, 0.35e-6, r_sd=180)
    f = series_resistance_fit(VG, i, 0.1, 0.9, 10e-6, 0.35e-6)
    assert np.isclose(f.R_sd, 180, rtol=1e-6)
    assert np.isclose(f.mu_cox, 2e-4, rtol=1e-6)


def test_joint_fit_recovers_geometry_ratio():
    """두 소자가 R_SD를 공유할 때, B 비율 = (L/W) 비율을 되찾아야 한다."""
    fits = {}
    for name, L, vt in (("S", 0.35e-6, 0.9), ("L", 10e-6, 1.0)):
        i = linear_region_current(VG, vt, 2e-4, 10e-6, L, r_sd=180)
        fits[name] = series_resistance_fit(VG, i, 0.1, vt, 10e-6, L)
    j = joint_series_resistance(fits)
    assert np.isclose(j["R_sd"], 180, rtol=1e-6)
    assert np.isclose(j["B_L"] / j["B_S"], 10 / 0.35, rtol=1e-6)


def test_lambda_recovered():
    vd = np.arange(0, 3.3 + 1e-9, 0.02)
    i = 1e-3 * (1 + 0.05 * vd)
    r = lambda_fit(vd, i, vd_min=1.0)
    assert np.isclose(r["lambda [1/V]"], 0.05, rtol=1e-9)


def test_body_effect_recovered():
    """2φF=0.8, γ=0.6로 만든 V_th에서 γ를 되찾는다 (점 5개)."""
    vb = np.array([0, -0.5, -1, -1.5, -2])
    vt = 0.7 + 0.6 * (np.sqrt(0.8 - vb) - np.sqrt(0.8))
    r = body_effect_fit(vb, vt)
    assert abs(r["2phiF [V]"] - 0.8) < 0.01
    assert abs(r["gamma [V^0.5]"] - 0.6) < 0.01


def test_doping_roundtrip():
    """N_A = 1e17 cm^-3, tox = 7.6 nm 에서의 γ를 넣으면 N_A가 돌아와야 한다."""
    tox, na = 7.6e-9, 1e23
    cox = 3.9 * 8.854e-12 / tox
    gamma = np.sqrt(2 * 1.602e-19 * 11.7 * 8.854e-12 * na) / cox
    assert np.isclose(doping_from_gamma(gamma, tox)["NA [cm^-3]"], 1e17, rtol=1e-6)
