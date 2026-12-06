"""F4: 물리 파라미터 추출 — 직렬저항 R_SD, 이동도 μC_ox, 채널 길이 변조 λ, 바디 효과 γ.

모두 '식을 변수에 대해 선형인 꼴로 바꾼 뒤 행렬 최소자승(4강)'으로 푼다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# 1) 직렬저항 R_SD와 μC_ox  (선형 영역, VD = 0.1 V)
# ---------------------------------------------------------------------------
# 선형 영역에서 소자 전체 저항 = 채널 밖 저항 + 채널 저항
#     R_tot = V_D / I_D = R_SD + R_ch
#     R_ch  = 1 / [ μC_ox · (W/L) · V_ov ],     V_ov = V_GS − V_th − V_D/2
# → R_tot = R_SD + B · (1/V_ov),   B = (L/W) / (μC_ox)
# x = 1/V_ov 로 놓으면 직선:  절편 = R_SD,  기울기 = B
# 게이트를 무한히 열면(1/V_ov → 0) 채널 저항이 0이 되고 R_SD만 남는다.


@dataclass
class SeriesResistanceFit:
    R_sd: float           # [Ω] 절편
    B: float              # [Ω·V] 기울기
    mu_cox: float         # [A/V²] = (L/W)/B   (W/L이 맞다는 가정)
    rmse: float           # [Ω]
    x: np.ndarray         # 1/V_ov
    r_tot: np.ndarray     # 측정 R_tot


def series_resistance_fit(vg, i_d, vd: float, vt: float, W: float, L: float,
                          vov_min: float = 0.5) -> SeriesResistanceFit:
    """R_tot = R_SD + B/V_ov 를 LSM으로 푼다. V_ov ≥ vov_min (강반전 영역)만 사용."""
    vov = vg - vt - vd / 2
    m = vov >= vov_min
    x = 1.0 / vov[m]
    r = vd / i_d[m]
    A = np.column_stack([np.ones_like(x), x])
    (r_sd, B), *_ = np.linalg.lstsq(A, r, rcond=None)
    rmse = float(np.sqrt(np.mean((A @ [r_sd, B] - r) ** 2)))
    return SeriesResistanceFit(r_sd, B, (L / W) / B, rmse, x, r)


def joint_series_resistance(fits: dict[str, SeriesResistanceFit]) -> dict:
    """두 소자가 R_SD를 공유한다고 놓고 한 번에 푼다.

    미지수 [R_SD, B_S, B_L]:
        ⎡1  x_S  0 ⎤ ⎡R_SD⎤   ⎡R_S⎤      Short 소자의 점들
        ⎣1   0  x_L⎦ ⎢B_S ⎥ ≈ ⎣R_L⎦      Long 소자의 점들
                     ⎣B_L ⎦
    B_L / B_S = (L/W)_Long / (L/W)_Short  → 두 소자의 '실효 기하 비율'을 측정값으로 얻는다.
    """
    names = list(fits)
    rows, rhs = [], []
    for j, n in enumerate(names):
        f = fits[n]
        block = np.zeros((f.x.size, 1 + len(names)))
        block[:, 0] = 1.0
        block[:, 1 + j] = f.x
        rows.append(block)
        rhs.append(f.r_tot)
    A, y = np.vstack(rows), np.concatenate(rhs)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rmse = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
    return {"R_sd": coef[0], **{f"B_{n}": coef[1 + j] for j, n in enumerate(names)}, "rmse": rmse}


# ---------------------------------------------------------------------------
# 2) 채널 길이 변조 λ  (출력 특성, 포화 영역)
# ---------------------------------------------------------------------------
# 포화 영역:  I_D = I_D0 · (1 + λ·V_DS)  =  I_D0 + (I_D0·λ)·V_DS   → V_DS에 대한 직선
#   절편 a = I_D0,  기울기 b = I_D0·λ   →  λ = b / a,  Early 전압 V_A = 1/λ


def saturation_onset(vd, gds, ratio: float = 0.15) -> float:
    """g_ds가 V_DS≈0 값의 ratio배 아래로 처음 떨어지는 V_DS (= 포화 시작점).

    장채널 공식 V_DS,sat = V_GS − V_th 는 속도 포화가 있는 단채널 소자에서 맞지 않으므로,
    F2에서 구한 g_ds로 '곡선이 실제로 평평해지는 곳'을 직접 찾는다.
    """
    below = np.flatnonzero(gds < ratio * gds[0])
    return float(vd[below[0]]) if below.size else np.inf


def lambda_fit(vd, i_d, vd_min: float) -> dict:
    """vd ≥ vd_min (포화 영역) 점들로 I_D = a + b·V_DS 를 맞춘다."""
    m = vd >= vd_min
    A = np.column_stack([np.ones(m.sum()), vd[m]])
    (a, b), *_ = np.linalg.lstsq(A, i_d[m], rcond=None)
    lam = b / a
    return {"lambda [1/V]": lam, "VA [V]": 1 / lam, "Id0 [A]": a, "n_points": int(m.sum())}


# ---------------------------------------------------------------------------
# 3) 바디 효과 γ  (V_B = 0, −0.5, −1 V)
# ---------------------------------------------------------------------------
#   V_th(V_SB) = V_th0 + γ·( √(2φ_F + V_SB) − √(2φ_F) ),   V_SB = −V_B
# 2φ_F를 정하면 x = √(2φ_F + V_SB) − √(2φ_F) 로 놓고 직선 LSM (절편 V_th0, 기울기 γ).
# 2φ_F는 직선이 아닌 곳에 들어 있으므로 후보값을 훑으면서(grid search) 잔차가 가장 작은 값을 고른다.


def body_effect_fit(vb, vt, two_phi_grid=np.linspace(0.5, 1.2, 141)) -> dict:
    vsb = -np.asarray(vb, dtype=float)
    vt = np.asarray(vt, dtype=float)
    best = None
    sweep = []
    for p in two_phi_grid:
        x = np.sqrt(p + vsb) - np.sqrt(p)
        A = np.column_stack([np.ones_like(x), x])
        (vt0, gamma), *_ = np.linalg.lstsq(A, vt, rcond=None)
        rss = float(np.sum((A @ [vt0, gamma] - vt) ** 2))
        sweep.append((p, gamma, rss))
        if best is None or rss < best[3]:
            best = (p, vt0, gamma, rss)
    sweep = np.array(sweep)
    return {"2phiF [V]": best[0], "Vt0 [V]": best[1], "gamma [V^0.5]": best[2],
            "rss": best[3], "sweep": sweep}


# 물리 상수 (SI)
Q = 1.602e-19
EPS0 = 8.854e-12
EPS_SI = 11.7 * EPS0
EPS_OX = 3.9 * EPS0
KT_Q = 0.02585          # 300 K
NI = 1.0e16             # [m^-3] = 1e10 cm^-3


def doping_from_gamma(gamma: float, tox: float) -> dict:
    """γ = √(2qε_si N_A)/C_ox 에서 N_A를 역산하고, 이론 2φ_F = 2(kT/q)ln(N_A/n_i)와 비교."""
    cox = EPS_OX / tox
    na = (gamma * cox) ** 2 / (2 * Q * EPS_SI)
    return {"Cox [F/m2]": cox, "NA [cm^-3]": na * 1e-6, "2phiF theory [V]": 2 * KT_Q * np.log(na / NI)}


def body_effect_self_consistent(vb, vt, tox: float) -> dict:
    """2φ_F를 '자기 일관'으로 정한다.

    점 3개만으로는 2φ_F가 정해지지 않으므로 물리 관계를 하나 더 쓴다:
      2φ_F 가정 → (LSM) γ → N_A = (γ·C_ox)²/(2qε_si) → 이론 2φ_F' = 2(kT/q)ln(N_A/n_i)
    가정값과 이론값이 같아지는 2φ_F (= 고정점)를 격자에서 찾는다. tox는 가정값이다.
    """
    r = body_effect_fit(vb, vt)
    sw = r["sweep"]                                   # 열: 2φ_F, γ, RSS
    theory = np.array([doping_from_gamma(g, tox)["2phiF theory [V]"] for g in sw[:, 1]])
    k = int(np.argmin(np.abs(theory - sw[:, 0])))
    p, gamma = sw[k, 0], sw[k, 1]
    x = np.sqrt(p - np.asarray(vb)) - np.sqrt(p)
    vt0 = float(np.mean(np.asarray(vt) - gamma * x))
    return {"2phiF [V]": p, "gamma [V^0.5]": gamma, "Vt0 [V]": vt0,
            **doping_from_gamma(gamma, tox), "sweep": sw, "theory": theory}
