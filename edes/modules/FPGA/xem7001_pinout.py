"""Draw the XEM7001 header diagram with FPGA ball labels on every pin.

Pin map from https://pins.opalkelly.com/pin_list/XEM7001 (cross-checked against the
JP1/JP2 pins used in projects/*/xem7001.xdc). Pin 1 is the square pad; pin 2 is across
from it in the other row, and numbering runs away from pin 1 along the header.

Usage:  python xem7001_pinout.py  ->  xem7001_pinout.png / .pdf next to this file
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

P = "3V3"
G = "GND"
V = "VCCO15"

JP1 = [P, P, "H1", "H2", "G1", "G2", "F2", "E1", "E2", "D1",
       "C1", "C2", "B1", "B2", "A2", "A3", "D4", "C4", G, G]

JP2 = [G, G, "SYSCLK5", "P10", "J1", "J3", "K2", "K1", P, P,
       "L2", "K3", "L3", "M1", "M2", "L4", "M4", "N1", G, G,
       "N2", "N3", "P1", "R1", "R2", "P3", "T2", "R3", "T3", "N4",
       G, G, "P4", "T4", "P5", "N6", "R5", "P8", "T5", "R6",
       P, P, "T9", "R7", "T7", "R8", "T8", "T10", G, G]

JP3 = [G, G, "A8", "D9", "C8", "D10", "A9", "C9", V, V,
       "B9", "A10", "B10", "C11", "B12", "A12", "C12", "F13", G, G,
       "A13", "A14", "E13", "B14", "C14", "A15", "B15", "B16", "C16", "D15",
       G, G, "D16", "D14", "E16", "E15", "G15", "F14", "H14", "G16",
       V, V, "H13", "H16", "F15", "G14", "E12", "SYSCLK4", G, G]

# Signals wired on the cryo-DAC scan-chain bench (projects/dac_scan_chain)
SIGNALS = {("JP2", 39): "scan_in", ("JP2", 37): "scan_clk", ("JP2", 35): "scan_en",
           ("JP2", 17): "scan_out", ("JP2", 15): "clk_ret", ("JP2", 13): "en_ret"}

# Which 50-pin header is drawn on top. Opal Kelly's docs don't say; check the silkscreen
# and swap if needed.
TOP, BOTTOM = ("JP2", JP2), ("JP3", JP3)

C_IO, C_PWR, C_GND, C_CLK, C_SIG = "#333333", "#c0392b", "#7f8c8d", "#8e44ad", "#0a7d3b"


def color(name):
    if name in (P, V):
        return C_PWR
    if name == G:
        return C_GND
    if name.startswith("SYSCLK"):
        return C_CLK
    return C_IO


def pad(ax, x, y, first):
    if first:
        ax.add_patch(Rectangle((x - 0.36, y - 0.36), 0.72, 0.72, fill=False, ec="#999", lw=1.2))
    else:
        ax.add_patch(Circle((x, y), 0.36, fill=False, ec="#999", lw=1.2))


def label(ax, x, y, jp, n, name, va):
    sig = SIGNALS.get((jp, n))
    if sig:
        ax.add_patch(Circle((x, y), 0.36, fc=C_SIG, alpha=0.25, ec="none"))
    lines = [f"{n}", name.replace("SYSCLK", "CLK")]
    # number nearest the pad
    txt = "\n".join(lines if va == "top" else lines[::-1])
    s = 1 if va == "bottom" else -1
    ax.text(x, y + 0.5 * s, txt, ha="center", va=va,
            fontsize=6.5, linespacing=1.05, color=C_SIG if sig else color(name),
            fontweight="bold" if sig else "normal")
    if sig:  # stagger neighbouring signal names so they don't collide
        dy = 1.1 + (0.35 if (n // 2) % 2 else 0.0)
        ax.text(x, y + dy * s, sig, ha="center", va=va, fontsize=6.5,
                color=C_SIG, fontweight="bold")


def header50(ax, x_pin1, y_odd, y_even, jp, pins):
    """Pin 1 at the right end of the odd row; numbers increase to the left."""
    for k in range(25):
        x = x_pin1 - k
        n_odd, n_even = 2 * k + 1, 2 * k + 2
        pad(ax, x, y_odd, k == 0)
        pad(ax, x, y_even, False)
        odd_above = y_odd > y_even
        label(ax, x, y_odd, jp, n_odd, pins[n_odd - 1], "bottom" if odd_above else "top")
        label(ax, x, y_even, jp, n_even, pins[n_even - 1], "top" if odd_above else "bottom")
    ax.add_patch(Rectangle((x_pin1 - 24.6, min(y_odd, y_even) - 0.6), 25.2,
                           abs(y_odd - y_even) + 1.2, fc="white", ec="none", zorder=-1))
    ax.text(x_pin1 + 0.9, (y_odd + y_even) / 2, jp, ha="left", va="center",
            fontsize=11, fontweight="bold")


def jp1(ax, x_odd, y_pin1):
    """2x10: pin 1 top-left, odd pins in the left column, numbers increase downward."""
    for k in range(10):
        y = y_pin1 - k
        n_odd, n_even = 2 * k + 1, 2 * k + 2
        for x, n, ha, dx in ((x_odd, n_odd, "right", -0.5), (x_odd + 1, n_even, "left", 0.5)):
            pad(ax, x, y, n == 1)
            name = JP1[n - 1]
            ax.text(x + dx, y, f"{n}  {name}" if ha == "left" else f"{name}  {n}",
                    ha=ha, va="center", fontsize=7.5, color=color(name))
    ax.add_patch(Rectangle((x_odd - 0.6, y_pin1 - 9.6), 2.2, 10.2, fc="white", ec="none", zorder=-1))
    ax.text(x_odd + 0.5, y_pin1 + 0.8, "JP1", ha="center", va="bottom", fontsize=11, fontweight="bold")


def main():
    fig, ax = plt.subplots(figsize=(17, 10))
    W, H = 34.0, 21.0
    ax.add_patch(Rectangle((0, 0), W, H, fc="#f7f7f7", ec="#1aa3cc", lw=2, zorder=-2))
    ax.add_patch(Rectangle((0, 7.2), 6.8, 4.6, fc="#00a3cc", ec="none"))
    ax.text(3.4, 9.5, "USB", ha="center", va="center", color="white", fontsize=16, fontweight="bold")

    x_pin1 = 31.0
    header50(ax, x_pin1, 19.0, 18.0, *TOP)       # top header: odd row on top
    header50(ax, x_pin1, 3.0, 2.0, *BOTTOM)      # bottom header: odd row on top
    jp1(ax, 25.0, 14.5)

    handles = [plt.Line2D([], [], ls="", marker="s", color=c, label=l) for c, l in
               ((C_IO, "FPGA I/O (ball)"), (C_PWR, "power"), (C_GND, "ground"),
                (C_CLK, "system clock"), (C_SIG, "DAC bench signal"))]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.24, 0.5), frameon=False, fontsize=9)

    ax.set_xlim(-0.3, W + 0.3)
    ax.set_ylim(-0.3, H + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"XEM7001 headers — FPGA balls (xc7a15t-ftg256)   [{TOP[0]} drawn on top, {BOTTOM[0]} on bottom]",
                 fontsize=12)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xem7001_pinout")
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(out + ".png")


if __name__ == "__main__":
    main()
