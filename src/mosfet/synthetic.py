"""F6: Monte Carlo 합성 I-V 데이터 — '정답 파라미터를 아는 가짜 측정'.

실측 데이터에는 정답이 없어서 추출기가 맞았는지 확인할 수 없다.
그래서 F5 모델로 가짜 소자를 만들어 측정한 것처럼 곡선을 생성한다.

  1) 공정 편차: 파라미터마다 가우시안 N(중심, σ²)에서 뽑는다 (5강 p17 normal_distribution).
     단 ±2σ 밖은 버리고 다시 뽑는다 (5강 p20 'Abandon both-end data')
     → 비현실적인 극단값(음수 이동도 등)이 생기지 않는다.
  2) 측정 잡음: I_meas = I + N(0, (rel·I)² + floor²)
     (상대 잡음 + 장비 바닥 잡음 수십 pA, data/README.md 참고)
  3) 실측과 같은 전압 격자로 곡선을 만든다 → 같은 추출 코드를 그대로 돌릴 수 있다.

쓰임: (a) 추출기 검증 (정답과 비교해 편향·산포 측정)  (b) F7 신경망 학습 데이터
"""
from __future__ import annotations

import numpy as np

from mosfet.model import PARAM_LOWER, PARAM_NAMES, PARAM_UPPER, drain_current

# 실측과 같은 격자 (Clarius 설정: 0.02 V 간격)
VG_T = np.round(np.arange(-0.5, 4.0 + 1e-9, 0.02), 4)    # transfer 스윕 V_GS (226점)
VD_LIN, VD_SAT = 0.1, 3.3
VD_O = np.round(np.arange(0.0, 3.3 + 1e-9, 0.02), 4)     # output 스윕 V_DS (166점)
VG_O = np.array([2.0, 3.0, 4.0, 5.0])                    # output 곡선의 V_GS (강반전만)

# 편차 크기: 이름 → (값, "abs" 절대 σ | "rel" 중심값 대비 σ)
PROCESS_SPEC = {   # 같은 웨이퍼의 소자 간 편차 정도 (현실적 크기)
    "Vt": (0.03, "abs"), "k": (0.05, "rel"), "theta": (0.10, "rel"), "Rsd": (0.10, "rel"),
    "lam": (0.10, "rel"), "Vc": (0.10, "rel"), "eta": (0.10, "rel"),
}
TRAIN_SPEC = {     # F7 학습용: 실측 두 소자 주변을 넓게 덮도록 크게
    "Vt": (0.15, "abs"), "k": (0.40, "rel"), "theta": (0.20, "abs"), "Rsd": (0.40, "rel"),
    "lam": (0.04, "abs"), "Vc": (0.50, "rel"), "eta": (0.03, "abs"),
}


def truncated_gaussian(mean, sigma, size: int, rng, k: float = 2.0) -> np.ndarray:
    """N(mean, σ²)에서 size개를 뽑되 |x − mean| > kσ 인 것은 버리고 다시 뽑는다."""
    mean, sigma = np.broadcast_arrays(np.asarray(mean, float), np.asarray(sigma, float))
    z = rng.standard_normal((size,) + mean.shape)
    bad = np.abs(z) > k
    while bad.any():                                  # 버린 자리만 다시 뽑기
        z[bad] = rng.standard_normal(int(bad.sum()))
        bad = np.abs(z) > k
    return mean + sigma * z


def spec_sigma(center, spec: dict) -> np.ndarray:
    """편차 표 → 파라미터별 절대 σ 벡터."""
    center = np.asarray(center, float)
    sig = np.zeros(center.size)
    for j, name in enumerate(PARAM_NAMES):
        val, kind = spec[name]
        sig[j] = val if kind == "abs" else val * abs(center[j])
    return sig


def sample_parameters(center, spec: dict, n: int, rng, k: float = 2.0) -> np.ndarray:
    """중심 파라미터 주변에서 소자 n개 → (n, 7). 물리적 범위 밖은 경계로 자른다."""
    P = truncated_gaussian(center, spec_sigma(center, spec), n, rng, k)
    return np.clip(P, PARAM_LOWER, PARAM_UPPER)


def add_noise(i, rng, rel: float = 0.005, floor: float = 20e-12) -> np.ndarray:
    """측정 잡음: 표준편차 sqrt((rel·I)² + floor²) 인 가우시안."""
    i = np.asarray(i, float)
    return i + rng.standard_normal(i.shape) * np.sqrt((rel * i) ** 2 + floor ** 2)


def simulate(P, rng=None, rel: float = 0.005, floor: float = 20e-12, chunk: int = 1000) -> dict:
    """파라미터 (n, 7) → 곡선 dict.

    lin, sat: (n, 226)  transfer @ V_DS = 0.1 / 3.3
    out     : (n, 4, 166) output @ V_GS = 2, 3, 4, 5
    rng가 None이면 잡음 없는 이상적 곡선.
    """
    P = np.atleast_2d(np.asarray(P, float))
    lin, sat, out = [], [], []
    for s in range(0, len(P), chunk):                 # 한꺼번에 하면 메모리가 커서 나눠서
        p = P[s:s + chunk].T[:, :, None]              # (7, m, 1): 소자 m개를 동시에 계산
        lin.append(drain_current(VG_T, VD_LIN, p))
        sat.append(drain_current(VG_T, VD_SAT, p))
        out.append(drain_current(VG_O[:, None], VD_O[None, :], p[..., None]))
    curves = {"lin": np.concatenate(lin), "sat": np.concatenate(sat), "out": np.concatenate(out)}
    if rng is not None:
        curves = {key: add_noise(v, rng, rel, floor) for key, v in curves.items()}
    return curves


def fit_points(lin, sat, out, i_min: float = 10e-6, out_stride: int = 3):
    """소자 하나의 곡선 → F5 피팅용 점 (V_GS, V_DS, I_D, 그룹). run_f5_fit.dataset과 같은 규칙."""
    vg, vd, i_d, grp = [], [], [], []
    for g, (curve, vdb) in enumerate(((lin, VD_LIN), (sat, VD_SAT))):
        m = curve > i_min
        vg.append(VG_T[m]); vd.append(np.full(m.sum(), vdb)); i_d.append(curve[m])
        grp.append(np.full(m.sum(), g))
    for vgb, curve in zip(VG_O, out):
        idx = np.flatnonzero((VD_O >= 0.1) & (curve > i_min))[::out_stride]
        vg.append(np.full(idx.size, vgb)); vd.append(VD_O[idx]); i_d.append(curve[idx])
        grp.append(np.full(idx.size, 2))
    return [np.concatenate(a) for a in (vg, vd, i_d, grp)]
