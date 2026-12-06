"""F6 실측 적용: 불확도와 Monte Carlo.

A. 실측 하이브리드 피팅(F5 M3b)의 부트스트랩 95 % 신뢰구간 vs 공분산 근사
B. Monte Carlo 추출기 검증: 정답을 아는 합성 소자로 추출 오차(편향·산포)를 잰다
C. F7용 합성 학습 데이터 생성 → data/synthetic/f6_train.npz (용량이 커서 git 제외, 재생성 가능)

실행: python src/run_f6_uncertainty.py          (약 수 분)
      python src/run_f6_uncertainty.py --quick  (반복 횟수 줄인 확인용)
출력: results/f6_bootstrap_{S,L}.png, f6_bootstrap_ci.csv, f6_mc_validation.png,
      f6_mc_validation.csv, f6_synthetic_examples.png
"""
import csv
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from mosfet.catalog import DEVICES, ROOT, load
from mosfet.extraction import vt_extrapolation
from mosfet.fitting import levenberg_marquardt
from mosfet.model import PARAM_LOWER, PARAM_NAMES, PARAM_SCALE, PARAM_UPPER, drain_current
from mosfet.synthetic import (PROCESS_SPEC, TRAIN_SPEC, VD_O, VG_O, VG_T, fit_points,
                              sample_parameters, simulate)
from mosfet.uncertainty import bootstrap, covariance_sd, mean_var, percentile_ci
from run_f5_fit import dataset, stepwise_parameters

OUT = ROOT / "results"
SYN = ROOT / "data" / "synthetic"
QUICK = "--quick" in sys.argv
N_BOOT = 30 if QUICK else 200
N_MC = 30 if QUICK else 300
N_TRAIN = 500 if QUICK else 20000
FREE = np.array([n != "Rsd" for n in PARAM_NAMES])        # Rsd는 F4 값 고정 (F5 하이브리드)
UNITS = {"Vt": "V", "k": "A/V^2", "theta": "1/V", "Rsd": "Ohm", "lam": "1/V", "Vc": "V", "eta": "V/V"}
VG_IDSAT = 3.3                                            # 예측 I_dsat: V_GS = V_DS = 3.3 V


def hybrid_fit(vg, vd, i_d, start):
    fun = lambda p: drain_current(vg, vd, p) / i_d - 1
    return levenberg_marquardt(fun, start, PARAM_SCALE, PARAM_LOWER, PARAM_UPPER, free=FREE)


# ---------------------------------------------------------------- A. 부트스트랩
def part_a(p2):
    rows, centers = [], {}
    for dev in DEVICES:
        vg, vd, i_d, _ = dataset(dev)
        p0 = p2[dev].copy()
        p0[2], p0[5] = 0.1, 2.0                            # F5와 같은 시작점
        hat = hybrid_fit(vg, vd, i_d, p0)
        centers[dev] = hat.p
        sd_cov = covariance_sd(lambda p: drain_current(vg, vd, p) / i_d - 1, hat.p, PARAM_SCALE, FREE)

        conv = []

        def refit(idx):
            res = hybrid_fit(vg[idx], vd[idx], i_d[idx], hat.p)   # 원래 해에서 시작 (빠름)
            conv.append(res.converged)
            return res.p

        t0 = time.perf_counter()
        samples = bootstrap(refit, i_d.size, N_BOOT, seed=10 + len(rows))
        dt = time.perf_counter() - t0
        lo, hi = percentile_ci(samples)
        idsat = drain_current(VG_IDSAT, 3.3, samples.T[:, :, None])[:, 0]
        idsat_hat = float(drain_current(VG_IDSAT, 3.3, hat.p))
        print(f"\n=== A. bootstrap {DEVICES[dev].name}: {N_BOOT} resamples x {i_d.size} points, "
              f"{dt:.0f} s, converged {np.mean(conv):.0%}, fit RMS {100 * hat.rms:.1f}%")
        print(f"{'param':6s}{'estimate':>12s}{'boot sd':>11s}{'cov sd':>11s}"
              f"{'95% CI low':>12s}{'95% CI high':>12s}  note")
        for j, name in enumerate(PARAM_NAMES):
            at_bound = FREE[j] and (np.isclose(hat.p[j], PARAM_LOWER[j]) or np.isclose(hat.p[j], PARAM_UPPER[j]))
            note = "fixed (F4)" if not FREE[j] else ("at bound" if at_bound else "")
            print(f"{name:6s}{hat.p[j]:12.4g}{samples[:, j].std():11.3g}{sd_cov[j]:11.3g}"
                  f"{lo[j]:12.4g}{hi[j]:12.4g}  {note}")
            rows.append({"device": dev, "param": name, "unit": UNITS[name], "estimate": hat.p[j],
                         "boot_mean": samples[:, j].mean(), "boot_sd": samples[:, j].std(),
                         "cov_sd": sd_cov[j], "ci95_lo": lo[j], "ci95_hi": hi[j], "note": note})
        ilo, ihi = percentile_ci(idsat)
        print(f"Idsat(VG=VD=3.3) {idsat_hat * 1e3:.3f} mA, 95% CI [{ilo * 1e3:.3f}, {ihi * 1e3:.3f}] mA "
              f"(+-{50 * (ihi - ilo) / idsat_hat:.2f}%)")
        rows.append({"device": dev, "param": "Idsat_model", "unit": "A", "estimate": idsat_hat,
                     "boot_mean": idsat.mean(), "boot_sd": idsat.std(), "cov_sd": np.nan,
                     "ci95_lo": ilo, "ci95_hi": ihi, "note": "VG=VD=3.3 V"})
        plot_bootstrap(dev, hat.p, samples, sd_cov, idsat, idsat_hat)

    with open(OUT / "f6_bootstrap_ci.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return centers


def plot_bootstrap(dev, p_hat, samples, sd_cov, idsat, idsat_hat):
    free_idx = np.flatnonzero(FREE)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, j in zip(axes.flat, free_idx):
        x = samples[:, j]
        ax.hist(x, bins=25, density=True, color="C0", alpha=0.6, label="bootstrap")
        if np.isfinite(sd_cov[j]) and sd_cov[j] > 0:
            g = np.linspace(p_hat[j] - 4 * sd_cov[j], p_hat[j] + 4 * sd_cov[j], 200)
            ax.plot(g, np.exp(-0.5 * ((g - p_hat[j]) / sd_cov[j]) ** 2) / (sd_cov[j] * np.sqrt(2 * np.pi)),
                    "C3--", lw=1.3, label="covariance (Gaussian)")
        lo, hi = percentile_ci(x)
        ax.axvspan(lo, hi, color="C1", alpha=0.12, label="95% CI")
        ax.axvline(p_hat[j], color="k", lw=1)
        ax.set_title(f"{PARAM_NAMES[j]} [{UNITS[PARAM_NAMES[j]]}]")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))
    ax = axes.flat[len(free_idx)]
    ax.hist(idsat * 1e3, bins=25, density=True, color="C2", alpha=0.6)
    ax.axvline(idsat_hat * 1e3, color="k", lw=1)
    ax.set_title("model $I_{dsat}$ @ $V_{GS}=V_{DS}$=3.3 V [mA]")
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"F6-A bootstrap ({len(samples)} resamples) — {DEVICES[dev].name}, Rsd fixed at F4 value")
    fig.tight_layout()
    fig.savefig(OUT / f"f6_bootstrap_{dev}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- B. Monte Carlo 검증
def part_b(center):
    """시나리오 2개: Rsd를 정답으로 고정 vs 모든 소자에 공칭값(F4 한 값) 고정."""
    rng = np.random.default_rng(2026)
    P = sample_parameters(center, PROCESS_SPEC, N_MC, rng)
    meas = simulate(P, rng=rng)                           # 잡음 넣은 '측정'
    scenarios = {"Rsd known": None, "Rsd = nominal": center[3]}
    est = {name: [] for name in scenarios}
    vt_ext, conv = [], []
    t0 = time.perf_counter()
    for j in range(N_MC):
        vt_ext.append(vt_extrapolation(VG_T, meas["lin"][j], 0.1)["Vt_ext"])   # F3 방법 그대로
        vg, vd, i_d, _ = fit_points(meas["lin"][j], meas["sat"][j], meas["out"][j])
        for name, rsd_fixed in scenarios.items():
            start = center.copy()
            start[3] = P[j, 3] if rsd_fixed is None else rsd_fixed
            res = hybrid_fit(vg, vd, i_d, start)
            est[name].append(res.p)
            conv.append(res.converged)
    vt_ext = np.array(vt_ext)
    print(f"\n=== B. Monte Carlo validation: {N_MC} synthetic Short devices x {len(scenarios)} scenarios, "
          f"{time.perf_counter() - t0:.0f} s, converged {np.mean(conv):.0%}")

    rows, rel_err = [], {}
    for sc in scenarios:
        e = np.array(est[sc])
        print(f"-- scenario: {sc}")
        print(f"{'param':8s}{'true mean':>12s}{'true sd':>11s}{'bias':>11s}{'error sd':>11s}{'rel sd':>9s}")
        for j, name in enumerate(PARAM_NAMES):
            if not FREE[j]:
                continue
            err = e[:, j] - P[:, j]
            ex, var = mean_var(P[:, j])
            rel = err / np.where(P[:, j] != 0, np.abs(P[:, j]), 1)
            rel_err[(sc, name)] = rel
            print(f"{name:8s}{ex:12.4g}{np.sqrt(var):11.3g}{err.mean():11.3g}{err.std():11.3g}"
                  f"{100 * rel.std():8.2f}%")
            rows.append({"scenario": sc, "quantity": name, "true_mean": ex, "true_sd": np.sqrt(var),
                         "bias": err.mean(), "error_sd": err.std(), "rel_error_sd": rel.std()})

    vt_eff = P[:, 0] - P[:, 6] * 0.1                     # V_DS = 0.1 V에서의 실제 문턱 (DIBL 반영)
    d_ext = vt_ext - vt_eff
    print(f"Vt_ext(F3 tangent) - true Vt(VD=0.1): bias {1e3 * d_ext.mean():+.1f} mV, sd {1e3 * d_ext.std():.1f} mV")
    rows.append({"scenario": "F3", "quantity": "Vt_ext - Vt_true(VD=0.1)", "true_mean": vt_eff.mean(),
                 "true_sd": vt_eff.std(), "bias": d_ext.mean(), "error_sd": d_ext.std(), "rel_error_sd": np.nan})

    idsat = drain_current(VG_IDSAT, 3.3, P.T[:, :, None])[:, 0]
    ex, var = mean_var(idsat)                             # 5강 p9: 실험적 E[X], Var[X]
    print(f"Idsat spread from process variation: E = {ex * 1e3:.3f} mA, sigma = {np.sqrt(var) * 1e3:.3f} mA "
          f"({100 * np.sqrt(var) / ex:.1f}%)")
    rows.append({"scenario": "process", "quantity": "Idsat", "true_mean": ex, "true_sd": np.sqrt(var),
                 "bias": np.nan, "error_sd": np.nan, "rel_error_sd": np.nan})
    with open(OUT / "f6_mc_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axes[0]
    names = [n for j, n in enumerate(PARAM_NAMES) if FREE[j]]
    for k, sc in enumerate(scenarios):
        pos = np.arange(len(names)) * 3 + k
        bp = ax.boxplot([100 * rel_err[(sc, n)] for n in names], positions=pos, widths=0.8,
                        showfliers=False, patch_artist=True)
        for b in bp["boxes"]:
            b.set_facecolor(f"C{k}")
            b.set_alpha(0.5)
        ax.plot([], [], "s", color=f"C{k}", alpha=0.5, label=sc)
    ax.set_xticks(np.arange(len(names)) * 3 + 0.5, names)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("(fit − true) / true [%]")
    ax.set_title("LM hybrid fit error: Rsd known vs Rsd fixed at nominal")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(1e3 * d_ext, bins=30, color="C1", alpha=0.7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("$V_{t,ext}$ − true $V_t$ [mV]")
    ax.set_title(f"F3 tangent method bias: {1e3 * d_ext.mean():+.0f} mV")
    ax = axes[2]
    ax.hist(idsat * 1e3, bins=30, color="C2", alpha=0.7)
    ax.axvline(ex * 1e3, color="k", lw=1)
    ax.axvspan((ex - np.sqrt(var)) * 1e3, (ex + np.sqrt(var)) * 1e3, color="k", alpha=0.08)
    ax.set_xlabel("$I_{dsat}$ @ 3.3 V [mA]")
    ax.set_title(f"Process MC: σ/μ = {100 * np.sqrt(var) / ex:.1f}%")
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle(f"F6-B Monte Carlo validation ({N_MC} synthetic Short devices, truncated Gaussian ±2σ, 0.5% noise)")
    fig.tight_layout()
    fig.savefig(OUT / "f6_mc_validation.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- C. F7 학습 데이터
def part_c(centers):
    rng = np.random.default_rng(7)
    half = N_TRAIN // 2
    P = np.concatenate([sample_parameters(centers[d], TRAIN_SPEC, half, rng) for d in DEVICES])
    origin = np.repeat(np.arange(len(DEVICES)), half)
    t0 = time.perf_counter()
    curves = simulate(P, rng=rng)
    SYN.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SYN / "f6_train.npz", P=P, origin=origin, vg_t=VG_T, vd_o=VD_O, vg_o=VG_O,
                        param_names=np.array(PARAM_NAMES), **curves)
    print(f"\n=== C. training set: {len(P)} synthetic devices, {time.perf_counter() - t0:.0f} s "
          f"-> {SYN / 'f6_train.npz'}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    pick = rng.choice(len(P), 80, replace=False)
    for j in pick:
        axes[0].plot(VG_T, curves["sat"][j] * 1e3, color="0.6", lw=0.5, alpha=0.6)
        axes[1].plot(VD_O, curves["out"][j, 2] * 1e3, color="0.6", lw=0.5, alpha=0.6)
    for k, dev in enumerate(DEVICES):
        s = load(dev, "transfer_sat")[0]
        axes[0].plot(s.v_sweep, s.i_drain * 1e3, f"C{k}", lw=2, label=f"measured {DEVICES[dev].name}")
        o = [c for c in load(dev, "output") if c.bias["G"] == 4.0][0]
        axes[1].plot(o.v_sweep, o.i_drain * 1e3, f"C{k}", lw=2, label=f"measured {DEVICES[dev].name}")
    axes[0].set_xlabel("$V_{GS}$ [V]")
    axes[0].set_title("Transfer $V_{DS}$ = 3.3 V")
    axes[1].set_xlabel("$V_{DS}$ [V]")
    axes[1].set_title("Output $V_{GS}$ = 4 V")
    for a in axes:
        a.set_ylabel("$I_D$ [mA]")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"F6-C synthetic training curves (80 of {len(P)}, grey) cover the measured devices")
    fig.tight_layout()
    fig.savefig(OUT / "f6_synthetic_examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    _, p2 = stepwise_parameters()
    centers = part_a(p2)
    part_b(centers["S"])
    part_c(centers)
    print("\nsaved to", OUT)
