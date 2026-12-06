"""F3 실측 적용: 가이드라인 파라미터 표 + 그래프.

실행: python src/run_f3_extraction.py
출력: results/f3_parameters.csv, results/f3_idsat.csv, results/f3_body_vt.csv,
      results/f3_extraction_{S,L}.png
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from mosfet.artifacts import detect_range_steps
from mosfet.catalog import DEVICES, ROOT, load
from mosfet.extraction import (current_at_density, fit_subthreshold, ioff_extrapolated,
                               transfer_parameters, vg_at_current, vt_extrapolation)

OUT = ROOT / "results"


def transfer_pair(dev):
    lin = load(dev, "transfer_lin")[0]
    sat = load(dev, "transfer_sat")[0]
    return lin.v_sweep, lin.i_drain, sat.v_sweep, sat.i_drain


def parameter_table() -> dict:
    table = {dev: transfer_parameters(*transfer_pair(dev), W=DEVICES[dev].W) for dev in DEVICES}
    keys = list(table["S"])
    with open(OUT / "f3_parameters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["parameter", "Short (L=0.35um)", "Long (L=10um)"])
        for k in keys:
            w.writerow([k, table["S"][k], table["L"][k]])
    print(f"{'parameter':32s} {'Short':>12s} {'Long':>12s}")
    for k in keys:
        s, l = table["S"][k], table["L"][k]
        fmt = (lambda x: f"{x:12.3e}") if "[A]" in k or "Ion/Ioff" in k or "ratio" in k else \
              (lambda x: f"{x:12.3f}" if isinstance(x, float) else f"{x:>12s}")
        print(f"{k:32s} {fmt(s)} {fmt(l)}")
    return table


def vt_ext_artifact_effect():
    """F2b 효과: 계단을 무시했을 때와 피했을 때 Vt_ext 차이."""
    print("\nVt_ext: window crossing steps vs segmented (F2b)")
    for dev in DEVICES:
        vg, i_d, *_ = transfer_pair(dev)
        naive = vt_extrapolation(vg, i_d, 0.1)
        fixed = vt_extrapolation(vg, i_d, 0.1, breaks=detect_range_steps(vg, i_d))
        print(f"  {dev}: {naive['Vt_ext']:.3f} V -> {fixed['Vt_ext']:.3f} V "
              f"(diff {1e3*(naive['Vt_ext']-fixed['Vt_ext']):+.0f} mV)")


def idsat_table():
    rows = []
    for dev in DEVICES:
        for c in load(dev, "output"):
            rows.append({"device": dev, "VG [V]": c.bias["G"],
                         "Idsat (VD=3.3V) [mA]": 1e3 * abs(c.i_drain[-1])})
    with open(OUT / "f3_idsat.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nIdsat [mA] at VD=3.3 V:  VG = 0..5 V")
    for dev in DEVICES:
        print(f"  {dev}: " + "  ".join(f"{r['Idsat (VD=3.3V) [mA]']:.3f}" for r in rows if r["device"] == dev))


def body_table():
    """Long 소자 VB별 Vt (γ 추출은 F4에서)."""
    rows = []
    W = DEVICES["L"].W
    for c in load("L", "body"):
        b = detect_range_steps(c.v_sweep, c.i_drain)
        rows.append({"VB [V]": c.bias["B"],
                     "Vt_ext [V]": vt_extrapolation(c.v_sweep, c.i_drain, 0.1, breaks=b)["Vt_ext"],
                     "Vt_lin [V]": vg_at_current(c.v_sweep, c.i_drain, current_at_density(100, W))})
    rows.sort(key=lambda r: -r["VB [V]"])
    with open(OUT / "f3_body_vt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nLong body bias:")
    for r in rows:
        print(f"  VB={r['VB [V]']:5.1f} V  Vt_ext={r['Vt_ext [V]']:.3f}  Vt_lin={r['Vt_lin [V]']:.3f}")


def plot_device(dev: str) -> None:
    vg_l, id_l, vg_s, id_s = transfer_pair(dev)
    W = DEVICES[dev].W
    i_vt, i_ss = current_at_density(100, W), current_at_density(10, W)
    b_l, b_s = detect_range_steps(vg_l, id_l), detect_range_steps(vg_s, id_s)
    ext = vt_extrapolation(vg_l, id_l, 0.1, breaks=b_l)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    # (a) 선형 스케일: 접선 외삽
    ax1.plot(vg_l, id_l * 1e6, "k.", ms=3, label="measured ($V_{DS}$=0.1 V)")
    a, b = ext["tangent"]
    vv = np.linspace(ext["Vx"], ext["V_gm_max"] + 0.8, 50)
    ax1.plot(vv, (a * vv + b) * 1e6, "C3-", label="tangent at $g_{m,max}$")
    ax1.plot(ext["V_gm_max"], np.interp(ext["V_gm_max"], vg_l, id_l) * 1e6, "C3o")
    ax1.axvline(ext["Vt_ext"], color="C3", ls="--", lw=1)
    ax1.text(ext["Vt_ext"] + 0.05, ax1.get_ylim()[1] * 0.85,
             f"$V_{{t,ext}}$ = {ext['Vt_ext']:.3f} V", color="C3")
    ax1.set_xlim(0, 3)
    ax1.set_xlabel("$V_{GS}$ [V]")
    ax1.set_ylabel("$I_D$ [µA]")
    ax1.set_title("(a) $V_{t,ext}$: g$_m$-max tangent − $V_{DS}$/2")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # (b) log 스케일: Vt_lin/sat, SS fit, Ioff
    for vg, i_d, br, vd, col in ((vg_l, id_l, b_l, 0.1, "C0"), (vg_s, id_s, b_s, 3.3, "C1")):
        ax2.semilogy(vg, np.abs(i_d), color=col, label=f"$V_{{DS}}$={vd} V")
        fit = fit_subthreshold(vg, i_d, i_ss, i_vt, breaks=br)
        vv = np.linspace(-0.1, vg[fit.idx[-1]] + 0.1, 50)
        k0 = fit.idx[0]
        ax2.semilogy(vv, np.abs(i_d[k0]) * 10 ** (fit.slope * (vv - vg[k0])), ":", color=col,
                     label=f"SS fit = {fit.ss_mV_per_dec:.0f} mV/dec")
        vt = vg_at_current(vg, i_d, i_vt)
        ax2.plot(vt, i_vt, "o", color=col)
        if vd == 3.3:
            ioff = ioff_extrapolated(vg, i_d, fit)
            ax2.plot(0, ioff, "s", color=col, mfc="none", ms=8, label=f"$I_{{off}}$ extrap = {ioff:.1e} A")
            ax2.plot(0, abs(np.interp(0, vg, i_d)), "x", color="k", ms=8, label="$I_D$($V_{GS}$=0) meas")
    ax2.axhline(i_vt, color="0.5", lw=0.8, ls="--")
    ax2.axhspan(i_ss, i_vt, color="0.9", zorder=0)
    ax2.set_ylim(1e-13, 1e-2)
    ax2.set_xlabel("$V_{GS}$ [V]")
    ax2.set_ylabel("$|I_D|$ [A]")
    ax2.set_title("(b) $V_{t,lin}$/$V_{t,sat}$ at 100 nA/µm, SS window 10–100 nA/µm (gray)")
    ax2.legend(fontsize=7, loc="lower right")
    ax2.grid(alpha=0.3)

    d = DEVICES[dev]
    fig.suptitle(f"F3 parameter extraction — {d.name} (W/L = {d.W*1e6:g}/{d.L*1e6:g} µm)")
    fig.tight_layout()
    fig.savefig(OUT / f"f3_extraction_{dev}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parameter_table()
    vt_ext_artifact_effect()
    idsat_table()
    body_table()
    for dev in DEVICES:
        plot_device(dev)
    print("\nsaved to", OUT)
