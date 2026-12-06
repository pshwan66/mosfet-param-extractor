"""F5: Gauss-Newton (Levenberg-Marquardt) 비선형 최소자승 피팅.

문제: 잔차 r(p) = (I_model(p) − I_meas) / I_meas  (상대오차) 의 제곱합을 최소로 하는 p 찾기.

선형 LSM(4강)은 한 번에 풀리지만, 모델이 p에 대해 비선형이면 반복해야 한다.
  1) 현재 p에서 모델을 직선으로 근사:  r(p + Δ) ≈ r(p) + J·Δ
     J = ∂r/∂p (야코비안 행렬, 각 파라미터를 살짝 바꿔 본 수치미분 = 3강)
  2) 그 직선 근사에 대해 '선형 LSM'을 푼다:  (JᵀJ)·Δ = −Jᵀr      ← Gauss-Newton
  3) p ← p + Δ, 수렴할 때까지 반복

Levenberg-Marquardt: (JᵀJ + μ·diag(JᵀJ))·Δ = −Jᵀr
  μ가 작으면 Gauss-Newton처럼 빠르고, 크면 조심스러운 경사하강처럼 동작한다.
  비용이 줄면 μ를 줄이고(대담하게), 늘면 μ를 키운다(조심스럽게).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FitResult:
    p: np.ndarray
    cost: float                      # 0.5·Σr²
    rms: float                       # 상대오차 RMS
    n_iter: int
    converged: bool
    history: list = field(default_factory=list)
    corr: np.ndarray | None = None   # 파라미터 상관행렬 (JᵀJ)⁻¹ 기반


def numerical_jacobian(fun, p, scale, h=1e-6):
    """J[:, j] = (r(p + h·scale_j·e_j) − r(p)) / h   (정규화 좌표 z = p/scale 기준 전진차분)."""
    r0 = fun(p)
    J = np.empty((r0.size, p.size))
    for j in range(p.size):
        dp = np.zeros_like(p)
        dp[j] = h * scale[j]
        J[:, j] = (fun(p + dp) - r0) / h
    return r0, J


def levenberg_marquardt(fun, p0, scale, lower, upper, free=None, max_iter: int = 300,
                        tol: float = 1e-7, mu0: float = 1e-3) -> FitResult:
    """fun(p) → 잔차 벡터. scale: 파라미터 크기(정규화용). lower/upper: 물리적 범위.

    free: True인 파라미터만 움직인다 (False = 다른 방법으로 구한 값을 고정).
    tol : 한 번 반복에서 비용이 이 비율보다 덜 줄면 수렴으로 본다.
    """
    p_full = np.clip(np.asarray(p0, float), lower, upper)
    free = np.ones(p_full.size, bool) if free is None else np.asarray(free, bool)
    if not free.all():
        # 고정 파라미터를 뺀 작은 문제로 바꿔서 풀고, 끝에 다시 합친다.
        def expand(q):
            full = p_full.copy()
            full[free] = q
            return full
        res = levenberg_marquardt(lambda q: fun(expand(q)), p_full[free], scale[free],
                                  lower[free], upper[free], None, max_iter, tol, mu0)
        corr = np.full((free.size, free.size), np.nan)
        if res.corr is not None:
            corr[np.ix_(free, free)] = res.corr
        res.p, res.corr = expand(res.p), corr
        return res

    p = p_full
    r, J = numerical_jacobian(fun, p, scale)
    cost = 0.5 * float(r @ r)
    mu = mu0
    history = [cost]
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        A = J.T @ J
        g = J.T @ r
        while True:
            try:
                dz = np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-12), -g)
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            p_new = np.clip(p + dz * scale, lower, upper)
            r_new = fun(p_new)
            cost_new = 0.5 * float(r_new @ r_new)
            if np.isfinite(cost_new) and cost_new < cost:
                break                      # 성공: 이 걸음을 받아들임
            mu *= 4                        # 실패: 더 조심스럽게
            if mu > 1e12:
                break
        if not (np.isfinite(cost_new) and cost_new < cost):
            converged = True               # 더 내려갈 곳이 없음 (극소점)
            break
        rel = (cost - cost_new) / max(cost, 1e-300)
        p, cost = p_new, cost_new
        mu = max(mu / 3, 1e-12)
        history.append(cost)
        r, J = numerical_jacobian(fun, p, scale)
        if rel < tol:
            converged = True
            break

    corr = None
    try:
        cov = np.linalg.inv(J.T @ J)
        d = np.sqrt(np.diag(cov))
        corr = cov / np.outer(d, d)
    except np.linalg.LinAlgError:
        pass
    rms = float(np.sqrt(2 * cost / r.size))
    return FitResult(p, cost, rms, it, converged, history, corr)
