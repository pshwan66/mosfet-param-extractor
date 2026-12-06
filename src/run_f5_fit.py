"""F5 실측 적용: 모델 비교 (교과서 / 단계별 추출 / 전체 피팅 / 하이브리드 피팅).

실행: python src/run_f5_fit.py
출력: results/f5_fit_{S,L}.png, results/f5_model_rms.png, results/f5_correlation_S.png,
      results/f5_fit_results.csv
"""
import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from mosfet.artifacts import detect_range_steps
from mosfet.catalog import DEVICES, ROOT, load
from mosfet.derivative import output_conductance
from mosfet.extraction import current_at_density, vg_at_current, vt_extrapolation
from mosfet.fitting import levenberg_marquardt
from mosfet.model import PARAM_NAMES, drain_current
from mosfet.params import (joint_series_resistance, lambda_fit, saturation_onset,
                           series_resistance_fit)

OUT = ROOT / "results"
I_MIN = 10e-6          # 강반전 영역만 사용 (모델이 subthreshold를 다루지 않음)
NO_VSAT = 1e6          # Vc → ∞ (속도 포화 없음)
SCALE = np.array([1.0, 1e-3, 0.1, 100.0, 0.05, 1.0, 0.05])
LOWER = np.array([-1.0, 1e-6, 0.0, 0.0, 0.0, 0.1, 0.0])
UPPER = np.array([3.0, 1.0, 5.0, 2000.0, 1.0, NO_VSAT, 0.5])
GROUPS = ("transfer VD=0.1", "transfer VD=3.3", "output")


def dataset(dev):
    """피팅용 측정점 (V_GS, V_DS, I_D, 그룹 번호)."""
    vg, vd, i_d, grp = [], [], [], []
    for g, kind in enumerate(("transfer_lin", "transfer_sat")):
        c = load(dev, kind)[0]
        m = c.i_drain > I_MIN
        vg.append(c.v_sweep[m]); i_d.append(c.i_drain[m])
        vd.append(np.full(m.sum(), c.bias["D"])); grp.append(np.full(m.sum(), g))
    for c in load(dev, "output"):
        if c.bias["G"] < 2:
            continue
        m = (c.v_sweep >= 0.1) & (c.i_drain > I_MIN)
        idx = np.flatnonzero(m)[::3]              # 3점마다 하나 (계산량 절약)
        vd.append(c.v_sweep[idx]); i_d.append(c.i_drain[idx])
        vg.append(np.full(idx.size, c.bias["G"])); grp.append(np.full(idx.size, 2))
    return [np.concatenate(a) for a in (vg, vd, i_d, grp)]


def stepwise_parameters():
    """F3·F4 결과로 M1(교과서), M2(단계별) 파라미터를 만든다."""
    vt, gm, fits, eta = {}, {}, {}, {}
    for dev, d in DEVICES.items():
        c = load(dev, "transfer_lin")[0]
        s = load(dev, "transfer_sat")[0]
        i_ref = current_at_density(100, d.W)
        eta[dev] = (vg_at_current(c.v_sweep, c.i_drain, i_ref) -
                    vg_at_current(s.v_sweep, s.i_drain, i_ref)) / (3.3 - 0.1)   # F3 DIBL [V/V]
        ext = vt_extrapolation(c.v_sweep, c.i_drain, 0.1,
                               breaks=detect_range_steps(c.v_sweep, c.i_drain))
        vt[dev], gm[dev] = ext["Vt_ext"], ext["gm_max"]
        fits[dev] = series_resistance_fit(c.v_sweep, c.i_drain, 0.1, vt[dev], d.W, d.L)
    joint = joint_series_resistance(fits)

    p1, p2 = {}, {}
    for dev in DEVICES:
        lams = []
        for c in load(dev, "output"):
            if c.bias["G"] - vt[dev] < 0.3:
                continue
            vmin = saturation_onset(c.v_sweep, output_conductance(c.v_sweep, c.i_drain)) + 0.2
            if (c.v_sweep >= vmin).sum() >= 20:
                lams.append(lambda_fit(c.v_sweep, c.i_drain, vmin)["lambda [1/V]"])
        # M1 교과서: 선형 영역 g_m = k·V_DS → k = g_m,max / V_DS. 그 외 효과 없음.
        p1[dev] = np.array([vt[dev], gm[dev] / 0.1, 0.0, 0.0, 0.0, NO_VSAT, 0.0])
        # M2 단계별: F4의 k(=1/B), R_SD, 평균 λ, F3의 DIBL을 대입. θ·속도포화는 단계별로 못 뽑으므로 0/∞.
        p2[dev] = np.array([vt[dev], 1 / joint[f"B_{dev}"], 0.0, joint["R_sd"],
                            float(np.mean(lams)), NO_VSAT, eta[dev]])
    return p1, p2


def rms_by_group(p, vg, vd, i_d, grp):
    rel = drain_current(vg, vd, p) / i_d - 1
    return [float(np.sqrt(np.mean(rel[grp == g] ** 2))) for g in range(3)] + \
           [float(np.sqrt(np.mean(rel ** 2)))]


def plot_fit(dev, models):
    d = DEVICES[dev]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    styles = {"M1 textbook": ("C2", ":"), "M2 stepwise (F3/F4)": ("C1", "--"),
              "M3a full fit (all free)": ("C4", "-."), "M3b hybrid (Rsd fixed)": ("C3", "-")}
    for ax, kind in zip(axes[:2], ("transfer_lin", "transfer_sat")):
        c = load(dev, kind)[0]
        ax.plot(c.v_sweep, c.i_drain * 1e3, "k.", ms=3, label="measured")
        for name, p in models.items():
            col, ls = styles[name]
            ax.plot(c.v_sweep, drain_current(c.v_sweep, c.bias["D"], p) * 1e3, color=col, ls=ls,
                    lw=1.5, label=name)
        ax.set_xlabel("$V_{GS}$ [V]")
        ax.set_ylabel("$I_D$ [mA]")
        ax.set_title(f"Transfer, $V_{{DS}}$ = {c.bias['D']:g} V")
        ax.set_ylim(0, c.i_drain.max() * 1e3 * 1.6)
    ax = axes[2]
    for c in load(dev, "output"):
        if c.bias["G"] < 2:
            continue
        ax.plot(c.v_sweep, c.i_drain * 1e3, "k.", ms=2)
        for name, p in models.items():
            col, ls = styles[name]
            ax.plot(c.v_sweep, drain_current(c.bias["G"], c.v_sweep, p) * 1e3, color=col, ls=ls, lw=1.2)
        ax.text(3.32, c.i_drain[-1] * 1e3, f"{c.bias['G']:g} V", fontsize=8, va="center")
    ax.set_xlabel("$V_{DS}$ [V]")
    ax.set_ylabel("$I_D$ [mA]")
    ax.set_title("Output, $V_{GS}$ = 2–5 V")
    ax.set_ylim(0, max(c.i_drain.max() for c in load(dev, "output")) * 1e3 * 1.5)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"F5 model comparison — {d.name} (W/L = {d.W*1e6:g}/{d.L*1e6:g} µm)")
    fig.tight_layout()
    fig.savefig(OUT / f"f5_fit_{dev}.png", dpi=150)
    plt.close(fig)


def plot_correlation(corr, dev):
    fig, ax = plt.subplots(figsize=(5, 4.3))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    n = len(PARAM_NAMES)
    ax.set_xticks(range(n), PARAM_NAMES)
    ax.set_yticks(range(n), PARAM_NAMES)
    for a in range(n):
        for b in range(n):
            ax.text(b, a, f"{corr[a, b]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title(f"Parameter correlation (M3a all free, {DEVICES[dev].name})")
    fig.tight_layout()
    fig.savefig(OUT / f"f5_correlation_{dev}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p1, p2 = stepwise_parameters()
    rows, summary = [], {}
    for dev in DEVICES:
        vg, vd, i_d, grp = dataset(dev)
        fun = lambda p: drain_current(vg, vd, p) / i_d - 1
        p0 = p2[dev].copy()
        p0[2], p0[5] = 0.1, 2.0                       # θ, Vc는 단계별로 못 구했으므로 대략값에서 시작
        t0 = time.perf_counter()
        res = levenberg_marquardt(fun, p0, SCALE, LOWER, UPPER)                 # 전부 자유
        t1 = time.perf_counter()
        free = np.array([n != "Rsd" for n in PARAM_NAMES])                       # Rsd는 F4 값 고정
        hyb = levenberg_marquardt(fun, p0, SCALE, LOWER, UPPER, free=free)
        t2 = time.perf_counter()
        models = {"M1 textbook": p1[dev], "M2 stepwise (F3/F4)": p2[dev],
                  "M3a full fit (all free)": res.p, "M3b hybrid (Rsd fixed)": hyb.p}
        print(f"\n=== {DEVICES[dev].name}: {i_d.size} points | "
              f"M3a {res.n_iter} iter {t1 - t0:.2f} s conv={res.converged} | "
              f"M3b {hyb.n_iter} iter {t2 - t1:.2f} s conv={hyb.converged}")
        print(f"{'model':24s}" + "".join(f"{h:>10s}" for h in PARAM_NAMES) +
              "   RMS rel. error: lin / sat / output / all")
        summary[dev] = {}
        for name, p in models.items():
            r = rms_by_group(p, vg, vd, i_d, grp)
            summary[dev][name] = r
            print(f"{name:24s}" + "".join(f"{x:10.4g}" for x in p) +
                  "   " + " / ".join(f"{100*x:5.1f}%" for x in r))
            rows.append({"device": dev, "model": name,
                         **{n: v for n, v in zip(PARAM_NAMES, p)},
                         **{f"rms_{g}": v for g, v in zip(GROUPS + ("all",), r)}})
        if res.corr is not None:
            i_r, i_t = PARAM_NAMES.index("Rsd"), PARAM_NAMES.index("theta")
            print(f"correlation(Rsd, theta) = {res.corr[i_r, i_t]:+.3f}")
            plot_correlation(res.corr, dev)
        plot_fit(dev, models)

    with open(OUT / "f5_fit_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(summary["S"])
    x = np.arange(len(names))
    for j, dev in enumerate(DEVICES):
        vals = [100 * summary[dev][n][3] for n in names]
        bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=DEVICES[dev].name)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylabel("RMS relative error [%]")
    ax.set_title("Model accuracy on measured I-V ($I_D$ > 10 µA)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "f5_model_rms.png", dpi=150)
    plt.close(fig)
    print("\nsaved to", OUT)
