"""F2b: SMU 전류 레인지 전환 아티팩트 검출.

현상
----
Keithley 4200 SMU는 'Limited Auto' 모드에서 전류가 커지면 측정 레인지를 10배 단위로 바꾼다.
실측 데이터에서 I_D가 약 4.5×10^n A를 넘는 순간마다 곡선이 계단처럼 불연속적으로 뛰었다
(Long 소자에서 한 번에 약 3배, 인접 구간의 정상 증가율은 약 1.2배).

계단의 앞쪽과 뒤쪽 중 어느 쪽이 참값인지는 이 데이터만으로는 판별할 수 없다.
따라서 곡선을 임의로 이어 붙이지 않고, 계단 위치만 찾아 '구간 경계(break)'로 표시한다.
미분 함수는 이 경계를 넘지 않는 창으로 계산한다 (derivative.local_poly_derivative의 breaks).

검출 방법 (로버스트 통계)
------------------------
1) y = log10|I_D|의 증분 Δy_k = y[k+1] - y[k] 를 구한다.
2) 주변 증분의 중앙값(median)을 '정상적인 증가율'로 보고 잔차 r_k = Δy_k - median 을 구한다.
3) 잔차의 MAD(중앙절대편차)로 잡음 크기 σ를 추정하고, r_k > n_sigma·σ 이면서
   min_jump(decade) 이상인 곳을 계단으로 판정한다.
평균·표준편차 대신 중앙값·MAD를 쓰는 이유: 계단 자체가 큰 이상치라 평균·표준편차를 왜곡하기 때문이다.
"""
from __future__ import annotations

import numpy as np

MAD_TO_SIGMA = 1.4826  # 정규분포에서 MAD × 1.4826 = 표준편차


def detect_range_steps(
    v: np.ndarray,
    i: np.ndarray,
    n_sigma: float = 6.0,
    min_jump: float = 0.05,
    floor: float = 5e-11,
    neighbors: int = 3,
) -> np.ndarray:
    """계단 위치 인덱스 배열을 돌려준다. 값 k는 'k와 k+1 사이에 계단이 있다'는 뜻.

    floor     : 이 전류 이하(측정 바닥 잡음)는 검사하지 않는다 [A]
    min_jump  : 잔차가 이 값(decade) 이상이어야 계단으로 인정 (0.05 dec ≈ 12 %)
    neighbors : 정상 증가율을 추정할 때 앞뒤로 볼 증분 개수
    """
    i_abs = np.maximum(np.abs(np.asarray(i, dtype=float)), 1e-15)
    y = np.log10(i_abs)
    dy = np.diff(y)
    n = len(dy)

    expected = np.empty(n)
    for k in range(n):
        around = np.r_[dy[max(0, k - neighbors):k], dy[k + 1:k + 1 + neighbors]]
        expected[k] = np.median(around)
    r = dy - expected
    sigma = MAD_TO_SIGMA * np.median(np.abs(r - np.median(r)))

    is_step = (r > max(n_sigma * sigma, min_jump)) & (i_abs[1:] > floor)
    return np.flatnonzero(is_step)


def segments(n: int, breaks: np.ndarray) -> list[tuple[int, int]]:
    """계단 위치로 나눈 구간 [lo, hi) 리스트."""
    edges = [0] + [int(b) + 1 for b in sorted(breaks)] + [n]
    return [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo]


def step_report(v: np.ndarray, i: np.ndarray, breaks: np.ndarray) -> list[dict]:
    """각 계단의 위치와 크기 (발표·README 표용)."""
    i_abs = np.abs(i)
    return [
        {"V": float(v[k + 1]), "I_before": float(i_abs[k]), "I_after": float(i_abs[k + 1]),
         "ratio": float(i_abs[k + 1] / i_abs[k])}
        for k in breaks
    ]
