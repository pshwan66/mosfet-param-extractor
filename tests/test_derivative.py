"""F2 수치미분 검증: 해석적 미분값을 아는 함수로 정확도를 확인한다.

실행: python -m pytest tests
"""
import numpy as np
from scipy.signal import savgol_filter

from mosfet.derivative import central_diff, local_poly_derivative

X = np.arange(-0.5, 4.0 + 1e-9, 0.02)   # 실측과 같은 V_GS 격자 (0.02 V 간격, 226점)


def test_polynomial_is_exact():
    """3차 다항식은 3차 국소 LSM으로 1·2차 미분 모두 (반올림 오차 수준까지) 정확해야 한다."""
    y = 2 * X**3 - X**2 + 0.5 * X + 1
    d1 = local_poly_derivative(X, y, window=9, order=3, deriv=1)
    d2 = local_poly_derivative(X, y, window=9, order=3, deriv=2)
    assert np.allclose(d1, 6 * X**2 - 2 * X + 0.5, atol=1e-8)
    assert np.allclose(d2, 12 * X - 2, atol=1e-6)


def test_central_diff_second_order_accuracy():
    """중앙차분의 내부 오차는 h²/6·y''' 수준: sin에서 h=0.02이면 약 7e-5 이하."""
    d = central_diff(X, np.sin(X))
    assert np.max(np.abs(d[1:-1] - np.cos(X[1:-1]))) < 1e-4


def test_matches_scipy_savgol_in_interior():
    """균일 간격 내부 점에서는 scipy의 Savitzky–Golay 미분과 같은 값이어야 한다 (구현 교차 검증)."""
    rng = np.random.default_rng(0)
    y = np.sin(X) + 0.01 * rng.standard_normal(X.size)
    ours = local_poly_derivative(X, y, window=9, order=2, deriv=1)
    ref = savgol_filter(y, window_length=9, polyorder=2, deriv=1, delta=0.02)
    assert np.allclose(ours[4:-4], ref[4:-4], atol=1e-10)


def test_lsm_suppresses_noise_better_than_central_diff():
    """잡음이 있을 때 국소 LSM 미분 오차가 중앙차분보다 작아야 한다 (F2를 쓰는 이유)."""
    rng = np.random.default_rng(1)
    y = np.sin(X) + 0.001 * rng.standard_normal(X.size)
    true = np.cos(X)
    err_cd = np.sqrt(np.mean((central_diff(X, y) - true) ** 2))
    err_lsm = np.sqrt(np.mean((local_poly_derivative(X, y, window=11) - true) ** 2))
    assert err_lsm < err_cd / 3
