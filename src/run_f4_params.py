"""F4 실측 적용: R_SD·μC_ox(두 소자 공동 피팅), λ, γ.

실행: python src/run_f4_params.py
출력: results/f4_series_resistance.png, results/f4_lambda.png, results/f4_body_effect.png,
      results/f4_parameters.csv
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from mosfet.artifacts import detect_range_steps
from mosfet.catalog import DEVICES, ROOT, load
from mosfet.derivative import output_conductance
from mosfet.extraction import vt_extrapolation
from mosfet.params import (body_effect_self_consistent, joint_series_resistance, lambda_fit,
                           saturation_onset, series_resistance_fit)

OUT = ROOT / "results"
TOX_ASSUMED = 7.6e-9   # 0.35 µm 3.3 V 공정의 대표 산화막 두께 (가정, 측정값 아님)
rows = []              # CSV로 저장할 결과


def record(name, value, unit="", note=""):
    rows.append({"parameter": name, "value": value, "unit": unit, "note": note})
    print(f"  {name:34s} {value:12.4g} {unit:8s} {note}")


def vt_ext(c):
    return vt_extrapolation(c.v_sweep, c.i_drain, c.bias["D"],
                            breaks=detect_range_steps(c.v_sweep, c.i_drain))["Vt_ext"]


def series_resistance():
    print("[1] Series resistance  R_tot = R_SD + B / V_ov   (VD = 0.1 V, V_ov >= 0.5 V)")
    fits = {}
    for dev, d in DEVICES.items():
        c = load(dev, "transfer_lin")[0]
        fits[dev] = series_resistance_fit(c.v_sweep, c.i_drain, 0.1, vt_ext(c), d.W, d.L)
        f = fits[dev]
        record(f"R_SD ({d.name}, separate fit)", f.R_sd, "Ohm", f"rmse {f.rmse:.1f} Ohm")
        record(f"B ({d.name})", f.B, "Ohm*V")
    joint = joint_series_resistance(fits)
    record("R_SD (joint fit)", joint["R_sd"], "Ohm", f"rmse {joint['rmse']:.1f} Ohm")
    ratio = joint["B_L"] / joint["B_S"]
    nominal = (DEVICES["L"].L / DEVICES["L"].W) / (DEVICES["S"].L / DEVICES["S"].W)
    record("B_L / B_S (effective L/W ratio)", ratio, "", f"nominal {nominal:.1f}")
    mu_cox = (DEVICES["S"].L / DEVICES["S"].W) / joint["B_S"]
    record("muCox (from Short, nominal W/L)", mu_cox * 1e6, "uA/V^2")
    cox = 3.9 * 8.854e-12 / TOX_ASSUMED
    record("mu0 (assumed tox 7.6 nm)", mu_cox / cox * 1e4, "cm^2/Vs")
    record("effective W/L of Long (same muCox)", 1 / (joint["B_L"] * mu_cox), "", "nominal 1")
    share = joint["R_sd"] / fits["S"].r_tot.min()
    record("R_SD share of Short R_tot @VG=4V", 100 * share, "%")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    xx = np.linspace(0, max(f.x.max() for f in fits.values()), 50)
    for (dev, f), col in zip(fits.items(), ("C0", "C1")):
        ax.plot(f.x, f.r_tot, ".", color=col, ms=4, label=f"{DEVICES[dev].name} measured")
        ax.plot(xx, joint["R_sd"] + joint[f"B_{dev}"] * xx, "-", color=col, lw=1.5,
                label=f"joint fit: B = {joint[f'B_{dev}']:.0f} Ω·V")
    ax.plot(0, joint["R_sd"], "k*", ms=12, label=f"$R_{{SD}}$ = {joint['R_sd']:.0f} Ω (shared)")
    ax.set_xlabel("$1/V_{ov}$ [1/V]   ($V_{ov} = V_{GS} - V_{t,ext} - V_{DS}/2$)")
    ax.set_ylabel("$R_{tot} = V_{DS}/I_D$ [Ω]")
    ax.set_title("Series resistance: $R_{tot} = R_{SD} + B/V_{ov}$ ($V_{DS}$=0.1 V)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "f4_series_resistance.png", dpi=150)
    plt.close(fig)
    return joint


def channel_length_modulation():
    print("\n[2] Channel-length modulation  I_D = I_D0 (1 + lambda V_DS)  (saturation)")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, (dev, d) in zip(axes, DEVICES.items()):
        vt = vt_ext(load(dev, "transfer_lin")[0])
        for c in load(dev, "output"):
            vg = c.bias["G"]
            if vg - vt < 0.3:
                continue                               # 꺼져 있거나 문턱 근처 → 제외
            line, = ax.plot(c.v_sweep, c.i_drain * 1e3, lw=1, label=f"VG={vg:g} V")
            gds = output_conductance(c.v_sweep, c.i_drain)
            vd_min = saturation_onset(c.v_sweep, gds) + 0.2   # 포화 시작점 + 여유
            m = c.v_sweep >= vd_min
            if m.sum() < 20:
                print(f"  {d.name} VG={vg:g} V: skipped (not saturated within 3.3 V)")
                continue
            if detect_range_steps(c.v_sweep[m], c.i_drain[m]).size:
                print(f"  {d.name} VG={vg:g} V: skipped (range step in fit window)")
                continue
            r = lambda_fit(c.v_sweep, c.i_drain, vd_min)
            vv = np.linspace(0, 3.3, 20)
            ax.plot(vv, r["Id0 [A]"] * (1 + r["lambda [1/V]"] * vv) * 1e3, "--",
                    color=line.get_color(), lw=0.8)
            record(f"lambda ({d.name}, VG={vg:g} V)", r["lambda [1/V]"], "1/V",
                   f"VA = {r['VA [V]']:.1f} V, fit VDS >= {vd_min:.2f} V")
        ax.set_title(f"{d.name} (L = {d.L*1e6:g} µm): dashed = saturation fit")
        ax.set_xlabel("$V_{DS}$ [V]")
        ax.set_ylabel("$I_D$ [mA]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "f4_lambda.png", dpi=150)
    plt.close(fig)


def body_effect():
    print("\n[3] Body effect (Long device, Vt_ext at VB = 0, -0.5, -1 V)")
    curves = load("L", "body")
    vb = np.array([c.bias["B"] for c in curves])
    vt = np.array([vt_ext(c) for c in curves])
    r = body_effect_self_consistent(vb, vt, TOX_ASSUMED)
    record("2phiF (self-consistent)", r["2phiF [V]"], "V", "tox 7.6 nm assumed")
    record("gamma", r["gamma [V^0.5]"], "V^0.5")
    record("Vt0", r["Vt0 [V]"], "V")
    record("NA (from gamma)", r["NA [cm^-3]"], "cm^-3")
    sw = r["sweep"]
    g_lo, g_hi = sw[:, 1].min(), sw[:, 1].max()
    record("gamma range over 2phiF 0.5-1.2 V", g_hi - g_lo, "V^0.5", f"{g_lo:.3f} ~ {g_hi:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    p = r["2phiF [V]"]
    x = np.sqrt(p - vb) - np.sqrt(p)
    ax1.plot(x, vt, "o", ms=8, label="measured $V_{t,ext}$")
    xx = np.linspace(0, x.max() * 1.1, 20)
    ax1.plot(xx, r["Vt0 [V]"] + r["gamma [V^0.5]"] * xx, "-",
             label=f"fit: γ = {r['gamma [V^0.5]']:.3f} V$^{{1/2}}$ (2φ$_F$ = {p:.2f} V)")
    for xi, vbi, vti in zip(x, vb, vt):
        ax1.annotate(f"VB={vbi:g} V", (xi, vti), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax1.set_xlabel(r"$\sqrt{2\phi_F + V_{SB}} - \sqrt{2\phi_F}$ [V$^{1/2}$]")
    ax1.set_ylabel("$V_{t,ext}$ [V]")
    ax1.set_title("Body effect (Long device)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(sw[:, 0], r["theory"], "C0-", label="2φ$_F$ from N$_A$(γ)  (theory)")
    ax2.plot(sw[:, 0], sw[:, 0], "k--", lw=1, label="assumed = theory")
    ax2.plot(p, p, "C3o", ms=9, label=f"self-consistent 2φ$_F$ = {p:.2f} V")
    ax2.set_xlabel("assumed 2φ$_F$ [V]")
    ax2.set_ylabel("2φ$_F$ computed from γ [V]")
    ax2.set_title("Self-consistent 2φ$_F$ (tox = 7.6 nm assumed)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "f4_body_effect.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    series_resistance()
    channel_length_modulation()
    body_effect()
    with open(OUT / "f4_parameters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nsaved to", OUT)
