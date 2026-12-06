"""F3: 측정 가이드라인 정의에 따른 소자 파라미터 추출.

| 파라미터 | 정의 (실험 수업 측정 가이드라인)                                   |
|----------|-------------------------------------------------------------------|
| Vt_ext   | VD=0.1 V, g_m 최대 지점 접선의 x절편 − VD/2                        |
| Vt_lin   | VD=0.1 V, I_D = 100 nA/µm × W 일 때 V_GS  (정전류법)               |
| Vt_sat   | VD=3.3 V, 같은 기준 전류에서의 V_GS                                 |
| SS       | I_D가 10 → 100 nA/µm 로 10배 늘 때 필요한 ΔV_GS [mV/dec]          |
| Ioff     | VD=3.3 V, subthreshold 직선을 V_GS=0까지 외삽한 전류               |
| GIDL     | VD=3.3 V, V_GS=0 실측 전류 vs 외삽 Ioff                            |
| DIBL     | (Vt_lin − Vt_sat) / (3.3 − 0.1) [mV/V]                            |
| Idsat    | 출력 특성에서 VD=3.3 V일 때의 I_D                                   |

레인지 전환 계단(F2b)이 있으므로 SS는 두 가지로 계산한다.
- ss_two_point : 가이드라인 그대로 (두 점의 V_GS 차이). 계단이 끼면 영향을 받는다.
- fit_subthreshold : log10(I_D) = s·V_GS + b_k  (구간 k마다 절편만 다르고 기울기 s는 공통)
  를 최소자승으로 푼다. 계단은 절편 b_k가 흡수하므로 기울기(=SS)는 계단에 영향받지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .artifacts import detect_range_steps
from .derivative import transconductance

NA_PER_UM = 1e-9 / 1e-6   # 1 nA/µm = 1e-3 A/m


def current_at_density(density_nA_per_um: float, W: float) -> float:
    """가이드라인의 'nA/µm' 기준을 실제 전류[A]로 환산. 예) 100 nA/µm × 10 µm = 1 µA."""
    return density_nA_per_um * NA_PER_UM * W


def vg_at_current(vg: np.ndarray, i_d: np.ndarray, i_target: float) -> float:
    """I_D가 처음으로 i_target을 넘는 V_GS (log 전류에서 선형 보간).

    전류는 V_GS에 대해 지수적으로 변하므로, log10(I_D)로 바꿔서 보간해야 정확하다.
    """
    y = np.log10(np.maximum(np.abs(i_d), 1e-15))
    yt = np.log10(i_target)
    above = np.flatnonzero(y >= yt)
    if above.size == 0 or above[0] == 0:
        return np.nan
    k = above[0]
    return float(vg[k - 1] + (yt - y[k - 1]) * (vg[k] - vg[k - 1]) / (y[k] - y[k - 1]))


def vt_extrapolation(vg: np.ndarray, i_d: np.ndarray, vd: float,
                     breaks: np.ndarray | None = None, half: int = 2) -> dict:
    """g_m 최대 지점 접선 외삽법 (ELR: Extrapolation in the Linear Region).

    1) 계단을 피한 g_m에서 최댓값 위치 k를 찾는다.
    2) k 주변 (2·half+1)개 점에 직선 I = a·V + b 를 최소자승으로 맞춘다 (= 그 지점의 접선).
    3) 접선이 I=0이 되는 V (x절편) = −b/a,  Vt_ext = x절편 − VD/2.
       (선형 영역 식 I ∝ (V_GS − V_th − VD/2)·VD 에서 VD/2를 보정하는 것)
    """
    gm = transconductance(vg, i_d, breaks=breaks)
    k = int(np.nanargmax(gm))
    lo, hi = max(k - half, 0), min(k + half + 1, len(vg))
    if breaks is not None:          # 접선 맞추는 점들도 계단을 넘지 않게
        for b in breaks:
            if lo <= b < k:
                lo = b + 1
            elif k <= b < hi - 1:
                hi = b + 1
    A = np.column_stack([vg[lo:hi], np.ones(hi - lo)])
    (a, b), *_ = np.linalg.lstsq(A, i_d[lo:hi], rcond=None)
    x_int = -b / a
    return {"Vt_ext": x_int - vd / 2, "Vx": x_int, "gm_max": gm[k], "V_gm_max": vg[k],
            "tangent": (a, b)}


@dataclass
class SubthresholdFit:
    slope: float            # d log10(I)/dV [dec/V]
    intercepts: np.ndarray  # 구간별 절편 b_k
    seg_of_point: np.ndarray
    idx: np.ndarray         # 피팅에 쓴 점의 인덱스
    rmse: float             # log10 단위 잔차

    @property
    def ss_mV_per_dec(self) -> float:
        return 1e3 / self.slope


def fit_subthreshold(vg: np.ndarray, i_d: np.ndarray, i_lo: float, i_hi: float,
                     breaks: np.ndarray | None = None) -> SubthresholdFit:
    """i_lo ≤ I_D ≤ i_hi 구간에서  log10 I = s·V + b_k  를 최소자승으로 푼다 (4강 행렬 LSM).

    설계 행렬 A의 열: [V, (구간1이면 1), (구간2이면 1), ...]
       ⎡V₁  1  0⎤          ⎡log I₁⎤
       ⎢V₂  1  0⎥ ⎡ s ⎤    ⎢log I₂⎥
       ⎢V₃  0  1⎥ ⎢b₁ ⎥ ≈  ⎢log I₃⎥     ← 계단 뒤 점은 b₂ 열에 1
       ⎣V₄  0  1⎦ ⎣b₂ ⎦    ⎣log I₄⎦
    모든 구간이 같은 기울기 s를 공유하므로 계단 높이는 b_k 차이로 흡수된다.
    """
    i_abs = np.abs(i_d)
    idx = np.flatnonzero((i_abs >= i_lo) & (i_abs <= i_hi))
    # 첫 번째 연속 구간만 사용 (잡음 때문에 범위 안팎을 오가는 점이 섞이는 것 방지)
    gaps = np.flatnonzero(np.diff(idx) > 1)
    if gaps.size:
        idx = idx[: gaps[0] + 1]

    edges = np.array(sorted(breaks)) if breaks is not None and len(breaks) else np.array([], int)
    seg = np.searchsorted(edges, idx, side="left")   # 각 점이 몇 번째 구간인지
    seg_ids, seg = np.unique(seg, return_inverse=True)
    A = np.zeros((idx.size, 1 + seg_ids.size))
    A[:, 0] = vg[idx]
    A[np.arange(idx.size), 1 + seg] = 1.0
    y = np.log10(i_abs[idx])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rmse = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
    return SubthresholdFit(coef[0], coef[1:], seg, idx, rmse)


def ss_two_point(vg: np.ndarray, i_d: np.ndarray, i_lo: float, i_hi: float) -> float:
    """가이드라인 정의 그대로: [V(i_hi) − V(i_lo)] / log10(i_hi/i_lo)  [mV/dec]."""
    return 1e3 * (vg_at_current(vg, i_d, i_hi) - vg_at_current(vg, i_d, i_lo)) / np.log10(i_hi / i_lo)


def ioff_extrapolated(vg: np.ndarray, i_d: np.ndarray, fit: SubthresholdFit,
                      v_target: float = 0.0) -> float:
    """subthreshold 직선을 V_GS = v_target(기본 0 V)까지 외삽한 전류.

    기준점은 피팅 구간에서 가장 낮은 전류 쪽 점(V_GS=0에 가장 가까운 점)의 '실측값'으로 잡고
    공통 기울기로 내려간다:  log I(0) = log I(V₁) − s·(V₁ − 0).
    (구간 절편 b_k 중 무엇을 쓸지 정할 필요가 없도록)
    """
    k = fit.idx[0]
    return float(10 ** (np.log10(abs(i_d[k])) - fit.slope * (vg[k] - v_target)))


def transfer_parameters(vg_lin, id_lin, vg_sat, id_sat, W: float,
                        vd_lin: float = 0.1, vd_sat: float = 3.3) -> dict:
    """가이드라인 표의 파라미터를 한 번에 계산한다."""
    i_vt = current_at_density(100, W)    # 100 nA/µm
    i_ss = current_at_density(10, W)     # 10 nA/µm
    b_lin = detect_range_steps(vg_lin, id_lin)
    b_sat = detect_range_steps(vg_sat, id_sat)

    ext = vt_extrapolation(vg_lin, id_lin, vd_lin, breaks=b_lin)
    vt_lin = vg_at_current(vg_lin, id_lin, i_vt)
    vt_sat = vg_at_current(vg_sat, id_sat, i_vt)

    fit_lin = fit_subthreshold(vg_lin, id_lin, i_ss, i_vt, breaks=b_lin)
    fit_sat = fit_subthreshold(vg_sat, id_sat, i_ss, i_vt, breaks=b_sat)
    ioff = ioff_extrapolated(vg_sat, id_sat, fit_sat)
    id_at_0 = float(abs(np.interp(0.0, vg_sat, id_sat)))

    return {
        "Vt_ext [V]": ext["Vt_ext"],
        "gm_max [uS]": ext["gm_max"] * 1e6,
        "V(gm_max) [V]": ext["V_gm_max"],
        "Vt_lin [V]": vt_lin,
        "Vt_sat [V]": vt_sat,
        "DIBL [mV/V]": 1e3 * (vt_lin - vt_sat) / (vd_sat - vd_lin),
        "SS_lin 2pt [mV/dec]": ss_two_point(vg_lin, id_lin, i_ss, i_vt),
        "SS_lin fit [mV/dec]": fit_lin.ss_mV_per_dec,
        "SS_sat 2pt [mV/dec]": ss_two_point(vg_sat, id_sat, i_ss, i_vt),
        "SS_sat fit [mV/dec]": fit_sat.ss_mV_per_dec,
        "Ioff extrap [A]": ioff,
        "Id(VG=0) meas [A]": id_at_0,
        "GIDL ratio meas/extrap": id_at_0 / ioff,
        "Ion (VG=4V,VD=3.3) [A]": float(abs(id_sat[-1])),
        "Ion/Ioff": float(abs(id_sat[-1])) / ioff,
        "steps in SS window (lin/sat)": f"{len(np.unique(fit_lin.seg_of_point))-1}/"
                                        f"{len(np.unique(fit_sat.seg_of_point))-1}",
    }
