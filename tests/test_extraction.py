"""F3 검증: 정답(SS, Vt)을 아는 가상 곡선으로 추출 알고리즘을 확인한다."""
import numpy as np

from mosfet.artifacts import detect_range_steps
from mosfet.extraction import (current_at_density, fit_subthreshold, ioff_extrapolated,
                               ss_two_point, vg_at_current, vt_extrapolation)

VG = np.arange(-0.5, 4.0 + 1e-9, 0.02)
W = 10e-6


def exp_curve(ss=0.090, v1=0.8, i1=1e-6):
    """순수 지수 곡선: SS가 정확히 ss [V/dec], V=v1에서 I=i1."""
    return i1 * 10 ** ((VG - v1) / ss)


def test_unit_conversion():
    assert np.isclose(current_at_density(100, W), 1e-6)   # 100 nA/µm × 10 µm = 1 µA


def test_constant_current_vt():
    assert np.isclose(vg_at_current(VG, exp_curve(v1=0.8), 1e-6), 0.8, atol=1e-9)


def test_ss_exact_on_exponential():
    i = exp_curve(ss=0.090)
    assert np.isclose(ss_two_point(VG, i, 1e-7, 1e-6), 90.0, atol=1e-6)
    fit = fit_subthreshold(VG, i, 1e-7, 1e-6)
    assert np.isclose(fit.ss_mV_per_dec, 90.0, atol=1e-6)


def test_ss_fit_ignores_range_step_but_two_point_does_not():
    """1 µA 아래에 ×2 계단을 넣으면: 2점법 SS는 틀어지고, 구간별 절편 LSM은 정확해야 한다."""
    i = exp_curve(ss=0.090)
    i_meas = i.copy()
    i_meas[i < 4.5e-7] *= 0.5                       # 4.5e-7 A 아래 구간을 절반으로 (계단)
    b = detect_range_steps(VG, i_meas)
    assert b.size == 1
    ss2 = ss_two_point(VG, i_meas, 1e-7, 1e-6)
    fit = fit_subthreshold(VG, i_meas, 1e-7, 1e-6, breaks=b)
    assert abs(ss2 - 90.0) > 10                      # 2점법: 10 mV/dec 이상 틀림
    assert np.isclose(fit.ss_mV_per_dec, 90.0, atol=0.5)


def test_ioff_extrapolation():
    i = exp_curve(ss=0.090, v1=0.8, i1=1e-6)         # V=0이면 1e-6 × 10^(-0.8/0.09)
    fit = fit_subthreshold(VG, i, 1e-7, 1e-6)
    assert np.isclose(ioff_extrapolated(VG, i, fit), 1e-6 * 10 ** (-0.8 / 0.09), rtol=1e-6)


def test_vt_extrapolation_on_linear_region_model():
    """선형 영역 식 I = k·(V_GS − Vt − VD/2)·VD 에서는 Vt_ext가 정확히 Vt."""
    vt, vd, k = 0.7, 0.1, 1e-3
    i = np.where(VG > vt + vd / 2, k * (VG - vt - vd / 2) * vd, 0.0)
    i = i / (1 + 0.3 * np.maximum(VG - vt, 0))     # 이동도 저하 → g_m에 최대점이 생기도록
    ext = vt_extrapolation(VG, i, vd)
    assert abs(ext["Vt_ext"] - vt) < 0.03
