"""F6: 추출한 파라미터를 얼마나 믿을 수 있나 — 불확도(신뢰구간).

두 가지 방법을 비교한다.

1) 공분산(선형 근사)
     LM이 끝난 점에서 모델을 직선으로 보고  cov = s²·(JᵀJ)⁻¹,  s² = Σr² / (n − m)
     (4강 LSM의 계수 분산 공식과 같은 꼴. J는 F5의 수치 야코비안)
     → 빠르지만, 모델이 많이 휘어 있거나 파라미터가 경계(예: θ = 0)에 붙어 있으면 틀린다.

2) 부트스트랩(재표본, bootstrap)
     측정점 n개 중에서 '복원추출'로 n개를 다시 뽑아(같은 점이 여러 번 뽑혀도 됨) 다시 피팅.
     이것을 B번 반복하면 파라미터 B개의 분포를 '실험으로' 얻는다.
     5강 p9에서 주사위를 실제로 던져 pdf·E[X]·Var[X]를 구한 것과 같은 아이디어이고,
     무작위 인덱스 뽑기는 rand() % N (5강 p4)에 해당한다.
     분포 모양을 가정하지 않고 2.5 %·97.5 % 백분위수를 95 % 신뢰구간으로 쓴다.
"""
from __future__ import annotations

import numpy as np

from mosfet.fitting import numerical_jacobian


def covariance_sd(fun, p, scale, free=None) -> np.ndarray:
    """선형 근사 표준편차. 고정(free=False) 파라미터는 NaN."""
    p = np.asarray(p, float)
    free = np.ones(p.size, bool) if free is None else np.asarray(free, bool)
    r, J = numerical_jacobian(fun, p, scale)          # J = ∂r/∂z,  z = p / scale
    Jf = J[:, free]
    s2 = float(r @ r) / (r.size - free.sum())          # 잔차 분산 (자유도 n − m)
    cov_z = s2 * np.linalg.pinv(Jf.T @ Jf)
    sd = np.full(p.size, np.nan)
    sd[free] = np.sqrt(np.diag(cov_z)) * np.asarray(scale)[free]   # z → p 단위로 되돌림
    return sd


def bootstrap(refit, n_points: int, n_boot: int = 200, seed: int = 0) -> np.ndarray:
    """refit(idx) → 파라미터 벡터.  idx는 0..n−1에서 복원추출한 인덱스 n개.

    seed를 고정하면 같은 난수열 → 결과 재현 가능 (5강 p22 srand).
    반환: (n_boot, m) 배열 — 행 하나가 재표본 한 번의 피팅 결과.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_points, n_points)      # 주사위를 n번 던지는 것과 같다
        out.append(np.asarray(refit(idx), float))
    return np.array(out)


def percentile_ci(samples, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """백분위수 신뢰구간 (아래, 위)."""
    a = 50 * (1 - level)
    lo, hi = np.percentile(samples, [a, 100 - a], axis=0)
    return lo, hi


def mean_var(x) -> tuple[np.ndarray, np.ndarray]:
    """실험적 평균·분산 (5강 p9):  E[X] = Σx/N,  Var[X] = Σx²/N − E[X]²."""
    x = np.asarray(x, float)
    ex = x.mean(axis=0)
    return ex, (x * x).mean(axis=0) - ex * ex
