"""F2b 검증: 정답(계단 위치, 참 g_m)을 아는 가상 곡선으로 검출·미분 정확도를 확인한다."""
import numpy as np

from mosfet.artifacts import detect_range_steps, segments
from mosfet.derivative import transconductance

VG = np.arange(-0.5, 4.0 + 1e-9, 0.02)


def smooth_mosfet(vg, vt=0.8, k=2e-4, ss=0.09, floor=1e-11):
    """문턱 아래는 지수, 위는 제곱법칙인 매끄러운 가상 I-V (EKV 형태의 보간식)."""
    n_vt = ss / np.log(10)  # SS [V/dec] → 지수 기울기 n·kT/q
    i = k * (2 * n_vt) ** 2 * np.log1p(np.exp((vg - vt) / (2 * n_vt))) ** 2
    return i + floor


def add_range_steps(i, thresholds=(4.5e-9, 4.5e-7, 4.5e-5), factor=0.4):
    """전류가 threshold를 넘기 전 구간을 factor배로 낮춰 '계단'을 인위적으로 만든다."""
    out = i.copy()
    for th in thresholds:
        out[i < th] *= factor
    return out


def test_detects_injected_steps():
    i_true = smooth_mosfet(VG)
    i_meas = add_range_steps(i_true)
    found = detect_range_steps(VG, i_meas)
    expected = [np.flatnonzero(i_true < th)[-1] for th in (4.5e-9, 4.5e-7, 4.5e-5)]
    assert list(found) == expected


def test_no_false_alarm_on_smooth_noisy_curve():
    rng = np.random.default_rng(0)
    i = smooth_mosfet(VG) * (1 + 0.01 * rng.standard_normal(VG.size))
    assert detect_range_steps(VG, i).size == 0


def test_segmented_gm_removes_fake_peak():
    """계단을 넘지 않는 창으로 미분하면 가짜 g_m 피크가 사라진다.

    단, 계단 아래 구간은 전류 자체가 factor배이므로 g_m도 factor배로 남는다.
    (구간 분할은 '가짜 피크'만 없애고 구간별 배율 오차는 없애지 못한다 = 이 방법의 한계)
    """
    factor = 0.6
    i_true = smooth_mosfet(VG)
    i_meas = add_range_steps(i_true, thresholds=(4.5e-5,), factor=factor)
    gm_true = transconductance(VG, i_true)
    breaks = detect_range_steps(VG, i_meas)
    k = breaks[0]

    gm_naive = transconductance(VG, i_meas)
    gm_seg = transconductance(VG, i_meas, breaks=breaks)

    above = slice(k + 1, k + 11)   # 계단 위 구간 (참값 그대로)
    below = slice(k - 9, k + 1)    # 계단 아래 구간 (factor배로 낮아진 구간)
    # 보정 전: 계단 근처에서 참값보다 30 % 이상 큰 가짜 피크
    assert np.max(gm_naive[k - 4:k + 5] / gm_true[k - 4:k + 5]) > 1.3
    # 보정 후: 위 구간은 참값, 아래 구간은 정확히 factor배 (가짜 피크 없음)
    assert np.allclose(gm_seg[above], gm_true[above], rtol=0.02)
    assert np.allclose(gm_seg[below], factor * gm_true[below], rtol=0.02)


def test_segments_cover_all_points():
    segs = segments(10, np.array([2, 6]))
    assert segs == [(0, 3), (3, 7), (7, 10)]
