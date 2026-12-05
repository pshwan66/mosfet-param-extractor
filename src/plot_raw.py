"""F1 검증: 파서로 읽은 원본 곡선을 그려서 Clarius 화면 캡처(data/raw/*.png)와 비교한다.

실행: python src/plot_raw.py   →  results/raw_*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mosfet.catalog import DEVICES, ROOT, load

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def plot_transfer(dev: str) -> None:
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11, 4))
    for kind, style in (("transfer_lin", "-"), ("transfer_sat", "--")):
        for c in load(dev, kind):
            lbl = f"VD={c.bias['D']:g} V ({c.run})"
            ax_lin.plot(c.v_sweep, c.i_drain * 1e3, style, label=lbl)
            ax_log.semilogy(c.v_sweep, np.abs(c.i_drain), style, label=lbl)
    d = DEVICES[dev]
    for ax in (ax_lin, ax_log):
        ax.set_xlabel("$V_{GS}$ [V]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax_lin.set_ylabel("$I_D$ [mA]")
    ax_log.set_ylabel("$|I_D|$ [A]")
    fig.suptitle(f"{d.name} NMOS transfer (W/L = {d.W*1e6:g}/{d.L*1e6:g} µm)")
    fig.tight_layout()
    fig.savefig(OUT / f"raw_transfer_{dev}.png", dpi=150)
    plt.close(fig)


def plot_output(dev: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in load(dev, "output"):
        ax.plot(c.v_sweep, c.i_drain * 1e3, label=f"VG={c.bias['G']:g} V")
    d = DEVICES[dev]
    ax.set_xlabel("$V_{DS}$ [V]")
    ax.set_ylabel("$I_D$ [mA]")
    ax.set_title(f"{d.name} NMOS output (W/L = {d.W*1e6:g}/{d.L*1e6:g} µm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"raw_output_{dev}.png", dpi=150)
    plt.close(fig)


def plot_body() -> None:
    """바디 바이어스: Long(사용)과 Short(제외) 데이터를 나란히 그려 판정 근거를 보여준다."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, dev, title in ((axes[0], "L", "Long (valid)"), (axes[1], "S", "Short (excluded)")):
        for c in load(dev, "body", include_invalid=True):
            ax.semilogy(c.v_sweep, np.abs(c.i_drain), label=f"VB={c.bias['B']:g} V ({c.run})")
        ax.set_title(f"{title}: VD = 0.1 V")
        ax.set_xlabel("$V_{GS}$ [V]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("$|I_D|$ [A]")
    fig.tight_layout()
    fig.savefig(OUT / "raw_body_bias.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for dev in DEVICES:
        plot_transfer(dev)
        plot_output(dev)
    plot_body()
    print("saved to", OUT)
