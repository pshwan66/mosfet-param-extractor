"""F6 검증: 잘린 가우시안, 여러 소자 동시 계산, 합성 잡음, 부트스트랩 vs 공분산."""
import numpy as np

from mosfet.model import drain_current
from mosfet.synthetic import VG_T, add_noise, simulate, truncated_gaussian
from mosfet.uncertainty import bootstrap, covariance_sd, mean_var, percentile_ci

P_TRUE = np.array([0.9, 6e-3, 0.15, 180.0, 0.05, 2.0, 0.05])


def test_truncated_gaussian_matches_theory():
    """±2σ로 자른 정규분포: 범위 안, 평균 유지, 표준편차 = 0.880σ (이론값)."""
    rng = np.random.default_rng(1)
    x = truncated_gaussian(5.0, 2.0, 200_000, rng, k=2.0)      # 5강 p20과 같은 N(5, 2²)
    assert np.all(np.abs(x - 5.0) <= 4.0)
    ex, var = mean_var(x)
    assert abs(ex - 5.0) < 0.01
    assert np.isclose(np.sqrt(var), 0.8796 * 2.0, rtol=0.01)


def test_vectorized_parameters_equal_loop():
    """소자 여러 개를 한 번에 계산한 결과 = 하나씩 계산한 결과."""
    P = np.array([P_TRUE, P_TRUE * [1.1, 0.8, 0.5, 1.3, 1.0, 2.0, 0.5], P_TRUE * [1, 1, 1, 0, 1, 1, 1]])
    c = simulate(P)
    for j, p in enumerate(P):
        assert np.allclose(c["lin"][j], drain_current(VG_T, 0.1, p), rtol=1e-9, atol=1e-18)
        assert np.allclose(c["out"][j, 2], drain_current(4.0, np.arange(0, 3.3 + 1e-9, 0.02), p),
                           rtol=1e-9, atol=1e-18)


def test_noise_level():
    rng = np.random.default_rng(2)
    i = np.full(100_000, 1e-3)
    rel = add_noise(i, rng, rel=0.005) / i - 1
    assert np.isclose(rel.std(), 0.005, rtol=0.02)


def line_data(n=60, seed=3):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    return x, 2.0 * x + 1.0 + 0.05 * rng.standard_normal(n)


def test_covariance_sd_matches_textbook_line_fit():
    """직선 y = a·x + b 에서 공분산 근사는 LSM 교과서 공식 σ_a = s/√Σ(x−x̄)² 와 같아야 한다."""
    x, y = line_data()
    A = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    s = np.sqrt(np.sum((A @ coef - y) ** 2) / (x.size - 2))
    sd = covariance_sd(lambda p: p[0] * x + p[1] - y, coef, np.array([1.0, 1.0]))
    assert np.isclose(sd[0], s / np.sqrt(np.sum((x - x.mean()) ** 2)), rtol=1e-4)


def test_bootstrap_agrees_with_covariance_for_linear_model():
    """선형 모델 + 가우시안 잡음이면 두 방법의 표준편차가 비슷해야 한다 (±25 %)."""
    x, y = line_data()

    def refit(idx):
        A = np.column_stack([x[idx], np.ones(idx.size)])
        return np.linalg.lstsq(A, y[idx], rcond=None)[0]

    full = refit(np.arange(x.size))
    samples = bootstrap(refit, x.size, n_boot=500, seed=0)
    sd_cov = covariance_sd(lambda p: p[0] * x + p[1] - y, full, np.array([1.0, 1.0]))
    assert np.allclose(samples.std(axis=0), sd_cov, rtol=0.25)
    lo, hi = percentile_ci(samples)
    assert np.all((lo < full) & (full < hi))
    # 같은 seed → 같은 결과 (재현성)
    assert np.array_equal(samples, bootstrap(refit, x.size, n_boot=500, seed=0))
