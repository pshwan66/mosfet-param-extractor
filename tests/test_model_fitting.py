"""F5 검증: 모델이 교과서 식으로 수렴하는지, 피팅이 정답 파라미터를 되찾는지."""
import numpy as np

from mosfet.fitting import levenberg_marquardt
from mosfet.model import drain_current, intrinsic_current

P_TRUE = np.array([0.9, 6e-3, 0.15, 180.0, 0.05, 2.0, 0.05])   # Vt, k, theta, Rsd, lam, Vc, eta
SCALE = np.array([1.0, 1e-3, 0.1, 100.0, 0.05, 1.0, 0.05])
LOWER = np.array([-1.0, 1e-6, 0.0, 0.0, 0.0, 0.1, 0.0])
UPPER = np.array([3.0, 1.0, 5.0, 2000.0, 1.0, 100.0, 0.5])


def test_reduces_to_square_law():
    """Rsd=θ=λ=η=0, Vc→∞ 이면 포화 전류 = k/2·(V_GS−Vt)²."""
    p = np.array([0.9, 1e-3, 0.0, 0.0, 0.0, 1e9, 0.0])
    i = drain_current(2.0, 3.0, p)
    assert np.isclose(i, 0.5e-3 * 1.1**2, rtol=1e-3)
    # 선형 영역: k·(V_ov − V_DS/2)·V_DS
    assert np.isclose(drain_current(3.0, 0.1, p), 1e-3 * (2.1 - 0.05) * 0.1, rtol=5e-3)  # 매끄러운 min 근사 오차 허용


def test_implicit_equation_is_satisfied():
    """구한 I를 다시 넣으면 I = I_int(V_GS − I·Rsd/2, V_DS − I·Rsd) 가 성립해야 한다."""
    vg, vd = np.array([1.5, 2.5, 4.0]), np.array([0.1, 1.0, 3.3])
    i = drain_current(vg, vd, P_TRUE)
    rhs = intrinsic_current(vg - i * P_TRUE[3] / 2, vd - i * P_TRUE[3], P_TRUE)
    assert np.allclose(i, rhs, rtol=1e-10)


def test_series_resistance_reduces_current():
    p0 = P_TRUE.copy()
    p0[3] = 0.0
    assert drain_current(4.0, 0.1, P_TRUE) < drain_current(4.0, 0.1, p0)


def synthetic_dataset(noise=0.002, seed=0):
    rng = np.random.default_rng(seed)
    vg_t = np.arange(1.3, 4.0 + 1e-9, 0.05)
    vd_o = np.arange(0.05, 3.3 + 1e-9, 0.1)
    vg = np.concatenate([vg_t, vg_t] + [np.full_like(vd_o, g) for g in (2, 3, 4, 5)])
    vd = np.concatenate([np.full_like(vg_t, 0.1), np.full_like(vg_t, 3.3)] + [vd_o] * 4)
    i = drain_current(vg, vd, P_TRUE) * (1 + noise * rng.standard_normal(vg.size))
    return vg, vd, i


def test_lm_recovers_parameters():
    vg, vd, i_meas = synthetic_dataset()
    fun = lambda p: (drain_current(vg, vd, p) - i_meas) / i_meas
    p0 = P_TRUE * np.array([1.1, 0.7, 2.0, 0.6, 1.5, 0.6, 2.0])   # 꽤 틀린 초기값
    res = levenberg_marquardt(fun, p0, SCALE, LOWER, UPPER)
    assert res.converged
    assert res.rms < 0.003                                    # 잡음(0.2 %) 수준까지 맞춤
    assert np.allclose(res.p, P_TRUE, rtol=0.05)


def test_fixed_parameter_stays_fixed():
    """free=False인 파라미터(Rsd)는 초기값 그대로, 나머지는 정답을 되찾아야 한다."""
    vg, vd, i_meas = synthetic_dataset()
    fun = lambda p: (drain_current(vg, vd, p) - i_meas) / i_meas
    p0 = P_TRUE * np.array([1.1, 0.7, 2.0, 1.0, 1.5, 0.6, 2.0])   # Rsd만 정답으로 고정
    free = np.array([True, True, True, False, True, True, True])
    res = levenberg_marquardt(fun, p0, SCALE, LOWER, UPPER, free=free)
    assert res.p[3] == P_TRUE[3]
    assert np.allclose(res.p, P_TRUE, rtol=0.05)


def test_dibl_lowers_threshold_at_high_vds():
    """η > 0 이면 같은 V_GS에서 V_DS가 클수록 문턱이 낮아져 전류가 (λ 없이도) 커진다."""
    p = P_TRUE.copy()
    p[4] = 0.0
    assert drain_current(1.2, 3.0, p) > drain_current(1.2, 1.5, p)
