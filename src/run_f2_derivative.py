"""F2 실측 적용: 중앙차분 vs 국소 LSM 미분 비교.

실행: python src/run_f2_derivative.py
출력: results/f2_gm_d2_{S,L}.png, results/f2_window_sweep.png, results/f2_gds.png
"""
import matplotlib.pyplot as plt
import numpy as np

from mosfet.catalog import DEVICES, ROOT, load
from mosfet.derivative import (central_diff, local_poly_derivative, output_conductance,
                               second_derivative, transconductance)

OUT = ROOT / "results"
WINDOWS = [5, 7, 9, 11, 15, 21]


def plot_gm_d2(dev: str) -> None:
    """선형 영역(VD=0.1 V) 전달 곡선의 g_m, d²I/dV²를 두 방법으로 비교."""
    c = load(dev, "transfer_lin")[0]
    vg, i_d = c.v_sweep, c.i_drain

    gm_cd = central_diff(vg, i_d)
    gm_lsm = transconductance(vg, i_d)
    d2_cd = central_diff(vg, gm_cd)          # 중앙차분을 두 번
    d2_lsm = second_derivative(vg, i_d)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(vg, i_d * 1e6, "k.-", ms=3)
    axes[0].set_ylabel("$I_D$ [µA]")
    axes[0].set_title("Measured $I_D$ ($V_{DS}$ = 0.1 V)")

    axes[1].plot(vg, gm_cd * 1e6, color="0.6", lw=1, label="central diff")
    axes[1].plot(vg, gm_lsm * 1e6, "C0", lw=2, label="local LSM (w=9, p=2)")
    axes[1].set_ylabel("$g_m$ [µS]")
    axes[1].set_title("Transconductance")

    axes[2].plot(vg, d2_cd * 1e6, color="0.6", lw=1, label="central diff ×2")
    axes[2].plot(vg, d2_lsm * 1e6, "C3", lw=2, label="local LSM (w=11, p=3)")
    axes[2].set_ylabel("$d^2I_D/dV_{GS}^2$ [µA/V²]")
    axes[2].set_title("2nd derivative")

    for ax in axes:
        ax.set_xlabel("$V_{GS}$ [V]")
        ax.grid(alpha=0.3)
        if ax is not axes[0]:
            ax.legend(fontsize=8)
    d = DEVICES[dev]
    fig.suptitle(f"F2 numerical derivative — {d.name} (W/L = {d.W*1e6:g}/{d.L*1e6:g} µm)")
    fig.tight_layout()
    fig.savefig(OUT / f"f2_gm_d2_{dev}.png", dpi=150)
    plt.close(fig)

    k_cd, k_lsm = np.argmax(gm_cd), np.argmax(gm_lsm)
    j_cd, j_lsm = np.argmax(d2_cd), np.argmax(d2_lsm)
    print(f"[{dev}] gm_max  central = {gm_cd[k_cd]*1e6:7.1f} uS @ {vg[k_cd]:.2f} V | "
          f"LSM = {gm_lsm[k_lsm]*1e6:7.1f} uS @ {vg[k_lsm]:.2f} V")
    print(f"[{dev}] d2 peak central @ {vg[j_cd]:.2f} V | LSM @ {vg[j_lsm]:.2f} V")


def plot_window_sweep() -> None:
    """창 크기가 g_m 최댓값과 그 위치에 주는 영향 (평활화 vs 왜곡 trade-off)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    print("\nwindow | gm_max S [uS] @VG | gm_max L [uS] @VG")
    rows = {}
    for dev, mk in (("S", "o-"), ("L", "s-")):
        c = load(dev, "transfer_lin")[0]
        gmax, vpos = [], []
        for w in WINDOWS:
            gm = local_poly_derivative(c.v_sweep, c.i_drain, window=w, order=2)
            k = np.argmax(gm)
            gmax.append(gm[k] * 1e6)
            vpos.append(c.v_sweep[k])
        rows[dev] = list(zip(gmax, vpos))
        axes[0].plot(WINDOWS, gmax, mk, label=DEVICES[dev].name)
        axes[1].plot(WINDOWS, vpos, mk, label=DEVICES[dev].name)
    for w, (gs, vs), (gl, vl) in zip(WINDOWS, rows["S"], rows["L"]):
        print(f"{w:6d} | {gs:7.1f} @ {vs:.2f} | {gl:7.1f} @ {vl:.2f}")
    axes[0].set_ylabel("max $g_m$ [µS]")
    axes[1].set_ylabel("$V_{GS}$ at max $g_m$ [V]")
    for ax in axes:
        ax.set_xlabel("LSM window [points] (×0.02 V)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Effect of smoothing window on $g_{m,max}$")
    fig.tight_layout()
    fig.savefig(OUT / "f2_window_sweep.png", dpi=150)
    plt.close(fig)


def plot_gds() -> None:
    """출력 특성의 g_ds: 포화 영역에서 작아지는 정도 → 이후 λ 추출에 사용."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, dev in zip(axes, ("S", "L")):
        for c in load(dev, "output"):
            if c.bias["G"] == 0:
                continue  # 꺼진 상태는 제외
            gds = output_conductance(c.v_sweep, c.i_drain)
            ax.semilogy(c.v_sweep, np.abs(gds), label=f"VG={c.bias['G']:g} V")
        d = DEVICES[dev]
        ax.set_title(f"{d.name} (L = {d.L*1e6:g} µm)")
        ax.set_xlabel("$V_{DS}$ [V]")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("$|g_{ds}|$ [S]")
    fig.suptitle("Output conductance $g_{ds} = dI_D/dV_{DS}$ (local LSM, w=9)")
    fig.tight_layout()
    fig.savefig(OUT / "f2_gds.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for dev in DEVICES:
        plot_gm_d2(dev)
    plot_window_sweep()
    plot_gds()
    print("\nsaved to", OUT)
