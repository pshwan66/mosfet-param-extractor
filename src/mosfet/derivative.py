"""F2: 수치미분 (3강 미분 + 4강 최소자승법).

MOSFET 분석에 필요한 미분
--------------------------
- 트랜스컨덕턴스   g_m  = dI_D/dV_GS        → V_th 외삽법(최대 g_m 지점), 이동도
- 출력 컨덕턴스    g_ds = dI_D/dV_DS        → λ (채널 길이 변조)
- 2차 미분         d²I_D/dV_GS²             → V_th 2차 미분 피크법

두 가지 방법을 제공한다.
1) central_diff        : 3강의 중앙차분. 간단하지만 측정 잡음과 계단(레인지 전환)에 취약하다.
2) local_poly_derivative: 각 점 주변 window개 점에 다항식을 최소자승(LSM)으로 맞춘 뒤
                          그 다항식을 미분한다 (= Savitzky–Golay 미분과 같은 원리).
"""
from __future__ import annotations

from math import factorial

import numpy as np


def central_diff(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """중앙차분 dy/dx (3강).

    내부 점:  (y[i+1] - y[i-1]) / (x[i+1] - x[i-1])     오차 O(h²)
    양 끝 점: 전진/후진 차분                             오차 O(h)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = np.empty_like(y)
    d[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    d[0] = (y[1] - y[0]) / (x[1] - x[0])
    d[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return d


def local_poly_derivative(
    x: np.ndarray,
    y: np.ndarray,
    window: int = 9,
    order: int = 2,
    deriv: int = 1,
    breaks: np.ndarray | None = None,
) -> np.ndarray:
    """국소 다항식 최소자승 미분 (Savitzky–Golay 방식, 4강 LSM 응용).

    각 점 x_i에 대해:
      1) x_i 주변 window개 점을 고른다 (양 끝에서는 창을 안쪽으로 밀어 넣는다).
      2) 거리 t = x - x_i 로 놓고  y ≈ c0 + c1·t + c2·t² + ... + c_p·t^p  를 LSM으로 맞춘다.
            A c = y,   A = [1, t, t², ..., t^p]  (window × (p+1) 행렬, Vandermonde)
            최소자승 해: c = argmin ||A c - y||²  (정규방정식 AᵀA c = Aᵀy 의 해)
      3) t = 0 (즉 x_i)에서의 k차 미분 = k! · c_k

    t를 x_i 기준으로 잡았기 때문에 다항식을 미분해서 t=0을 대입하면 계수 하나만 남는다.
    x 간격이 일정하지 않아도 동작한다.

    Parameters
    ----------
    window : 맞출 점의 개수 (홀수). 클수록 매끄럽지만 급한 변화가 뭉개진다.
    order  : 다항식 차수 p (deriv 이상이어야 함).
    deriv  : 미분 차수 k (1 = g_m, 2 = d²I/dV²).
    breaks : (F2b) 계단 위치 인덱스. k가 있으면 k와 k+1 사이를 창이 넘지 않는다.
             구간이 window보다 짧으면 구간 전체를 쓰고, order+2점보다 짧으면 NaN.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if window % 2 == 0 or window > n:
        raise ValueError("window는 데이터 개수 이하의 홀수여야 합니다.")
    if order < deriv:
        raise ValueError("order는 deriv 이상이어야 합니다.")

    # 각 점이 속한 구간 [seg_lo, seg_hi). breaks가 없으면 전체가 한 구간.
    edges = [0] + ([] if breaks is None else [int(b) + 1 for b in sorted(breaks)]) + [n]
    out = np.full(n, np.nan)
    for seg_lo, seg_hi in zip(edges[:-1], edges[1:]):
        w = min(window, seg_hi - seg_lo)
        if w < order + 2:          # 점이 너무 적으면 기울기를 믿을 수 없음
            continue
        half = w // 2
        for i in range(seg_lo, seg_hi):
            lo = min(max(i - half, seg_lo), seg_hi - w)   # 구간 끝에서는 창을 안쪽으로 이동
            t = x[lo:lo + w] - x[i]
            A = np.vander(t, order + 1, increasing=True)  # 열: 1, t, t², ...
            # lstsq는 QR/SVD 기반이라 AᵀA를 직접 역행렬로 푸는 것보다 수치적으로 안정적이다.
            coef, *_ = np.linalg.lstsq(A, y[lo:lo + w], rcond=None)
            out[i] = factorial(deriv) * coef[deriv]
    return out


def transconductance(vg: np.ndarray, i_d: np.ndarray, window: int = 9,
                     breaks: np.ndarray | None = None) -> np.ndarray:
    """g_m = dI_D/dV_GS [S]."""
    return local_poly_derivative(vg, i_d, window=window, order=2, deriv=1, breaks=breaks)


def output_conductance(vd: np.ndarray, i_d: np.ndarray, window: int = 9) -> np.ndarray:
    """g_ds = dI_D/dV_DS [S]."""
    return local_poly_derivative(vd, i_d, window=window, order=2, deriv=1)


def second_derivative(vg: np.ndarray, i_d: np.ndarray, window: int = 11,
                      breaks: np.ndarray | None = None) -> np.ndarray:
    """d²I_D/dV_GS² [A/V²]. 2차 미분은 잡음을 더 크게 키우므로 창을 더 넓게 잡는다."""
    return local_poly_derivative(vg, i_d, window=window, order=3, deriv=2, breaks=breaks)
