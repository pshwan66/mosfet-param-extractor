"""F5: 직렬저항을 포함한 MOSFET I-V 모델 (강반전 영역).

파라미터 벡터 p = [Vt, k, theta, Rsd, lam, Vc, eta]
  Vt    : 문턱전압 (V_DS = 0 기준) [V]
  k     : μ0·C_ox·W/L [A/V²]
  theta : 이동도 저하 계수 [1/V]      μ_eff = μ0 / (1 + θ·V_ov)
  Rsd   : 소스+드레인 직렬저항 [Ω]    (소스·드레인에 절반씩)
  lam   : 채널 길이 변조 [1/V]
  Vc    : 속도 포화 전압 E_sat·L [V] (클수록 장채널, 무한대면 교과서 식)
  eta   : DIBL 계수 [V/V]             V_th = Vt − η·V_DS'  (F3의 DIBL[mV/V]/1000)

1) 내부 소자 (직렬저항 없는 '진짜 채널')
     V_ov  = V_GS' − (Vt − η·V_DS')             (문턱 근처에서 매끄럽게: softplus)
     β     = k / (1 + θ·V_ov)
     V_sat = V_ov·Vc / (V_ov + Vc)              속도 포화 때문에 V_ov보다 일찍 포화
     V_de  = min(V_DS', V_sat)                  (매끄러운 min)
     I     = β·(V_ov − V_de/2)·V_de / (1 + V_de/Vc) · (1 + λ·V_DS')
   Vc → ∞, θ = λ = η = 0 이면 교과서 Level-1 제곱법칙과 같다.

2) 직렬저항: 단자 전압 중 일부가 R_S, R_D에서 떨어진다
     V_GS' = V_GS − I·Rsd/2,   V_DS' = V_DS − I·Rsd
   I가 양변에 다 있는 '암시적(implicit) 방정식'이라 수치적으로 근을 찾아야 한다 (이분법).
"""
from __future__ import annotations

import numpy as np

PARAM_NAMES = ["Vt", "k", "theta", "Rsd", "lam", "Vc", "eta"]
PARAM_SCALE = np.array([1.0, 1e-3, 0.1, 100.0, 0.05, 1.0, 0.05])    # 정규화용 대략 크기
PARAM_LOWER = np.array([-1.0, 1e-6, 0.0, 0.0, 0.0, 0.1, 0.0])       # 물리적 하한
PARAM_UPPER = np.array([3.0, 1.0, 5.0, 2000.0, 1.0, 1e6, 0.5])      # 상한 (Vc 1e6 ≈ 속도포화 없음)
SMOOTH_V = 0.04      # softplus 폭 [V]: 문턱 근처를 매끄럽게 (피팅 안정성용)
SMOOTH_SAT = 0.005   # 선형↔포화 전환을 매끄럽게 하는 폭 [V]


def _softplus(x, w):
    """max(x, 0)의 매끄러운 버전: w·ln(1 + e^(x/w))."""
    return w * np.logaddexp(0.0, x / w)


def _smooth_min(a, b, d=SMOOTH_SAT):
    """min(a, b)의 매끄러운 버전 (BSIM의 V_dseff 형태)."""
    t = a - b - d
    return a - 0.5 * (t + np.sqrt(t * t + 4 * d * a))


def intrinsic_current(vgs, vds, p):
    """직렬저항이 없는 내부 채널 전류 [A]."""
    vt, k, theta, _, lam, vc, eta = p
    vds = np.maximum(vds, 0.0)
    vov = _softplus(vgs - (vt - eta * vds), SMOOTH_V)
    beta = k / (1 + theta * vov)
    vsat = vov * vc / (vov + vc)
    vde = _smooth_min(vsat, vds)
    return beta * (vov - vde / 2) * vde / (1 + vde / vc) * (1 + lam * vds)


def drain_current(vgs, vds, p, n_iter: int = 60):
    """직렬저항을 포함한 단자 전류 [A].

    g(I) = I − I_int(V_GS − I·Rsd/2, V_DS − I·Rsd) = 0 의 근을 이분법으로 찾는다.
    I가 커질수록 내부 전압이 줄어 I_int가 작아지므로 g는 단조 증가 → 근이 하나뿐이다.
    탐색 구간: [0, I_int(V_GS, V_DS)]  (Rsd가 없을 때가 최대 전류)

    p의 각 원소가 배열이어도 된다 (예: p.shape = (7, n, 1) → 소자 n개를 한 번에 계산, F6).
    """
    vgs, vds = np.broadcast_arrays(np.asarray(vgs, float), np.asarray(vds, float))
    rsd = np.asarray(p[3], float)
    hi = intrinsic_current(vgs, vds, p)
    if np.all(rsd <= 0):
        return hi
    hi = np.minimum(hi, np.maximum(vds, 0) / np.maximum(rsd, 1e-30))   # 전류가 V_DS/Rsd를 넘을 수는 없다
    lo = np.zeros_like(hi)
    for _ in range(n_iter):                          # 60번이면 구간이 2^-60배로 줄어듦
        mid = 0.5 * (lo + hi)
        g = mid - intrinsic_current(vgs - mid * rsd / 2, vds - mid * rsd, p)
        lo = np.where(g < 0, mid, lo)
        hi = np.where(g < 0, hi, mid)
    return 0.5 * (lo + hi)
