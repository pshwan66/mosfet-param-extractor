"""F2b 실측 적용: 레인지 전환 계단 검출 + 구간 분할 미분.

실행: python src/run_f2b_artifacts.py
출력: results/f2b_steps.csv, results/f2b_steps_{S,L}.png, results/f2b_gm_fixed.png
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from mosfet.artifacts import detect_range_steps, step_report
from mosfet.catalog import DEVICES, ROOT, load
from mosfet.derivative import transconductance

OUT = ROOT / "results"
KINDS = ("transfer_lin", "transfer_sat", "body")


def collect_steps() -> list[dict]:
    """모든 유효 전달 곡선에서 계단을 찾아 표로 만든다."""
    rows = []
    for dev in DEVICES:
        for kind in KINDS:
            for c in load(dev, kind):
                breaks = detect_range_steps(c.v_sweep, c.i_drain)
                for r in step_report(c.v_sweep, c.i_drain, breaks):
                    rows.append({"device": dev, "kind": kind, "run": c.run,
                                 "VD": c.bias.get("D"), "VB": c.bias.get("B"), **r})
    with open(OUT / "f2b_steps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_steps(dev: str) -> None:
    """log I_D 위에 검출된 계단과 레인지 경계(4.5×10^n A)를 표시."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for kind, style in (("transfer_lin", "-"), ("transfer_sat", "--")):
        for c in load(dev, kind):
            b = detect_range_steps(c.v_sweep, c.i_drain)
            line, = ax.semilogy(c.v_sweep, np.abs(c.i_drain), style,
                                label=f"VD={c.bias['D']:g} V ({c.run}): {len(b)} steps")
            ax.plot(c.v_sweep[b + 1], np.abs(c.i_drain[b + 1]), "o", mfc="none",
                    color=line.get_color(), ms=8)
    for e in range(-11, -2):
        ax.axhline(4.5 * 10.0**e, color="0.7", lw=0.6, ls=":")
    ax.set_xlabel("$V_{GS}$ [V]")
    ax.set_ylabel("$|I_D|$ [A]")
    ax.set_title(f"{DEVICES[dev].name}: detected range-change steps (o)\n"
                 "dotted: 4.5×10$^n$ A (observed switching level)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"f2b_steps_{dev}.png", dpi=150)
    plt.close(fig)


def plot_gm_fixed() -> None:
    """선형 영역 g_m: 기존(창이 계단을 넘음) vs 구간 분할."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    print("device | gm_max naive [uS] @VG | gm_max segmented [uS] @VG")
    for ax, dev in zip(axes, DEVICES):
        c = load(dev, "transfer_lin")[0]
        vg, i_d = c.v_sweep, c.i_drain
        b = detect_range_steps(vg, i_d)
        gm0 = transconductance(vg, i_d)
        gm1 = transconductance(vg, i_d, breaks=b)
        ax.plot(vg, gm0 * 1e6, color="0.6", label="LSM, window crosses steps")
        ax.plot(vg, gm1 * 1e6, "C0", lw=2, label="LSM, segmented (F2b)")
        for k in b:
            ax.axvline(vg[k + 1], color="C3", lw=0.6, alpha=0.5)
        k0, k1 = np.nanargmax(gm0), np.nanargmax(gm1)
        print(f"{dev:6s} | {gm0[k0]*1e6:7.1f} @ {vg[k0]:.2f} | {gm1[k1]*1e6:7.1f} @ {vg[k1]:.2f}")
        ax.set_title(f"{DEVICES[dev].name} ($V_{{DS}}$ = 0.1 V); red: steps")
        ax.set_xlabel("$V_{GS}$ [V]")
        ax.set_ylabel("$g_m$ [µS]")
        ax.set_xlim(0.5, 4)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "f2b_gm_fixed.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rows = collect_steps()
    print(f"{len(rows)} steps found. I_before (A) of each step:")
    for dev in DEVICES:
        ib = sorted(r["I_before"] for r in rows if r["device"] == dev and r["kind"] == "transfer_lin")
        print(f"  {dev} transfer_lin: " + ", ".join(f"{x:.1e}" for x in ib))
    for dev in DEVICES:
        plot_steps(dev)
    plot_gm_fixed()
    print("saved to", OUT)
