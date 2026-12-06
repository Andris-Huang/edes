"""Wiring of the cryo-DAC setup at 4 K with VDD18 from a 1.5 V battery (11/08 battery run; copy of
testing_11052026/wiring/dac_cryo_wiring.py with Siglent CH2 replaced by the cell). Original 11/05 notes: DAC board (micro-D-sub-25) in the cryo chamber (RT)
-> long cryo D-sub cables -> D-sub to BNC breakout -> breadboard with two NLSV8T244 level shifters -> XEM7001 JP2, supplies from the
Siglent SPD3303X-E. Breadboard and JP2 as in the 2026-10-30 photo (testing_10292026/wiring), checked
against edes/modules/FPGA/projects/dac_scan_chain/xem7001.xdc; "?" marks connections hidden in that photo.

NLSV8T244 (onsemi, unidirectional A -> B): 1 VCCA, 2-9 A1-A8, 10 GND, 11 /OE, 12-19 B8-B1,
20 VCCB. On the TE-S020 adapters pin n and pin 21-n share a breadboard column (one in the
upper half, one in the lower half).

Usage:  python dac_battery_wiring.py  ->  /home/electron/data/DAC_summary_11092026/wiring/dac_battery_wiring.png / .pdf
"""
import os, sys
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../FPGA'))
DY = 7.0                                                    # DAC board moved up to make room for the cryo cables
from xem7001_pinout import JP2   # edes/modules/FPGA

NAMES = {1: "VCCA", 10: "GND", 11: "/OE", 20: "VCCB",
         **{k: f"A{k-1}" for k in range(2, 10)}, **{k: f"B{20-k}" for k in range(12, 20)}}

# breadboard column N is drawn at x = 31 - N (col 30 on the left, col 1 on the right, as in the photo)
X = lambda col: 31 - col
ROWS = dict(zip("abcde", (15, 14, 13, 12, 11))) | dict(zip("fghij", (8, 7, 6, 5, 4)))
TOP_P, TOP_M, BOT_P, BOT_M = 18.2, 17.2, 1.8, 0.8          # rails
JP2_ODD, JP2_EVEN = -2.2, -3.2
JP2_X = lambda pin: X(3) + (pin - 1) // 2 * -1               # JP2 pin 1 sits under breadboard col ~3

C_SIG, C_PWR, C_GND, C_UNK = "#0a7d3b", "#c0392b", "#555555", "#999999"
C_CRYO = "#4a6fa5"


def hole(ax, x, y, fc="white"):
    ax.add_patch(Rectangle((x - 0.17, y - 0.17), 0.34, 0.34, fc=fc, ec="#aaa", lw=0.6, zorder=1))


def wire(ax, pts, color, lw=2.6, ls="-", z=4):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)
    for x, y in (pts[0], pts[-1]):
        ax.add_patch(Circle((x, y), 0.12, fc=color, ec="k", lw=0.5, zorder=z + 1))


def chip(ax, name, cols, pin1_lower_left, role):
    """cols: (leftmost col, rightmost col) of the adapter; pins sit in rows c (upper) and i (lower)."""
    left, right = X(cols[0]), X(cols[1])
    ax.add_patch(FancyBboxPatch((left - 0.45, ROWS["i"] - 0.45), right - left + 0.9, ROWS["c"] - ROWS["i"] + 0.9,
                                boxstyle="round,pad=0.02", fc="#1e6b3a", ec="k", lw=1, alpha=0.9, zorder=2))
    for k in range(10):
        x = left + k
        if pin1_lower_left:                       # lower row 1..10 left->right, upper row 20..11
            lo, up = 1 + k, 20 - k
        else:                                     # upper row 1..10 right->left, lower row 11..20
            lo, up = 11 + k, 10 - k
        for pin, y, va, dy in ((up, ROWS["c"], "top", -0.3), (lo, ROWS["i"], "bottom", 0.3)):
            ax.add_patch(Circle((x, y), 0.2, fc="#d4af37", ec="k", lw=0.5, zorder=3))
            ax.text(x, y + dy, f"{pin}\n{NAMES[pin]}" if va == "top" else f"{NAMES[pin]}\n{pin}",
                    ha="center", va=va, fontsize=6.3, color="white", zorder=3, linespacing=1.0)
    ax.text((left + right) / 2, (ROWS["c"] + ROWS["i"]) / 2, f"{name}\nNLSV8T244\n{role}",
            ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=3)


def label(ax, x, y, s, color, ha="center", va="center", fs=7.5, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=0.6, alpha=0.95), **kw)


def main():
    fig, ax = plt.subplots(figsize=(19, 23))

    # ---------------- DAC board (abstract) ----------------
    ax.add_patch(FancyBboxPatch((3, 23.5 + DY), 25, 3.2, boxstyle="round,pad=0.1", fc="#eaf4ea", ec="k", lw=1.2))
    ax.text(15.5, 26.1 + DY, "cryo-DAC PCB + carrier  (micro-D-sub-25), in the cryo chamber at 4 K",
            ha="center", fontsize=12, fontweight="bold")
    db = {8: ("buffer_en", 9.0), 9: ("scan_in", 13.0), 10: ("scan_clk", 15.5), 11: ("scan_en", 18.0), 12: ("scan_out", 21.5)}
    for pin, (sig, x) in db.items():
        ax.add_patch(Rectangle((x - 0.8, 23.6 + DY), 1.6, 0.9, fc="white", ec="k", lw=0.8))
        ax.text(x, 24.05 + DY, f"pin {pin}", ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x, 24.8 + DY, sig, ha="center", va="bottom", fontsize=8.5, color=C_SIG, fontweight="bold")
    for x, sig, c in ((23.6, "VDD09", C_PWR), (25.4, "VDD18", C_PWR), (27.1, "DAC_ch0", "#7b4fa0")):
        ax.add_patch(Rectangle((x - 0.75, 23.6 + DY), 1.5, 0.9, fc="white", ec=c, lw=0.8))
        ax.text(x, 24.05 + DY, sig, ha="center", va="center", fontsize=7, color=c, fontweight="bold")
    ax.text(25.4, 24.85 + DY, "(DAC full scale)", ha="center", va="bottom", fontsize=6.5, color=C_PWR)
    ax.text(25.4, 25.35 + DY, "SMA", ha="center", va="bottom", fontsize=8, color="#555", fontweight="bold")
    ax.text(4.0, 24.05 + DY, "GND and the other\nDAC channels: other pins", ha="left", va="center", fontsize=7.5, color="#555")

    # ---------------- long cryo cables (new 2026-11-05) ----------------
    ax.add_patch(FancyBboxPatch((7.6, 24.9), 20.2, DY - 1.7, boxstyle="round,pad=0.15", fc="#dfe7f2", ec=C_CRYO,
                                lw=1.5, ls="--", zorder=0))
    ax.text(17.7, 23.5 + DY / 2 + 0.2, "Chip micro-D-sub -> long cryo D-sub cables -> D-sub to BNC breakout",
            ha="center", va="center", fontsize=11, color=C_CRYO, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_CRYO, lw=1))
    for x in (9.0, 13.0, 15.5, 18.0, 21.5):
        ax.plot([x, x], [23.6, 23.6 + DY], color="#7b4fa0" if x == 9.0 else "#222" if x == 21.5 else "#9a9a9a",
                lw=2.6, zorder=3)

    # ---------------- breadboard ----------------
    ax.add_patch(Rectangle((-0.3, BOT_M - 0.8), 31.6, TOP_P - BOT_M + 1.6, fc="#f4f4f0", ec="#bbb", lw=1, zorder=0))
    ax.add_patch(Rectangle((-0.3, 9.1), 31.6, 0.8, fc="#e4e4dc", ec="none", zorder=0))     # centre gap
    for col in range(1, 31):
        for y in ROWS.values():
            hole(ax, X(col), y)
        for y in (16.0, 3.0):
            ax.text(X(col), y, str(col), ha="center", va="center", fontsize=7.5, color="#222", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.08", fc="#f4f4f0", ec="none", alpha=0.85))
    for r, y in ROWS.items():
        ax.text(-0.05, y, r, ha="center", va="center", fontsize=7.5, color="#777")
        ax.text(31.05, y, r, ha="center", va="center", fontsize=7.5, color="#777")
    for y, sign, txt, c in ((TOP_P, "+", "+ rail: 0.9 V (VDD09)", C_PWR), (TOP_M, "-", "- rail: GND", C_GND),
                            (BOT_P, "+", "+ rail: 3.3 V (from JP2-9/10)", C_PWR), (BOT_M, "-", "- rail: GND (JP2-1/2, 49/50)", C_GND)):
        ax.plot([0.4, 30.6], [y - 0.32] * 2 if sign == "-" else [y + 0.32] * 2, color="#3a7bd5" if sign == "-" else "#d9534f", lw=1)
        for col in range(1, 31):
            if col % 6:
                hole(ax, X(col), y)
        ax.text(-0.4, y, sign, ha="right", va="center", fontsize=12, color=c, fontweight="bold")
        ax.text(31.5, y, txt, ha="left", va="center", fontsize=8.5, color=c)

    chip(ax, "U1 (down)", (26, 17), True, "A 3.3 V -> B 0.9 V")
    chip(ax, "U2 (up)", (12, 3), False, "A 0.9 V -> B 3.3 V")

    # power / ground of the shifters
    wire(ax, [(X(26), ROWS["j"]), (X(26), BOT_P)], "#f0732a")                  # U1 VCCA 3.3 V
    wire(ax, [(X(17), ROWS["j"]), (X(17), BOT_M)], "#e8c51c")                  # U1 GND
    wire(ax, [(X(26), ROWS["a"]), (X(26.0), TOP_P)], "#1a9e9e")                # U1 VCCB 0.9 V
    wire(ax, [(X(3), ROWS["a"]), (X(3), TOP_P)], "#e8c51c")                    # U2 VCCA 0.9 V
    wire(ax, [(X(3), ROWS["j"]), (X(3), BOT_P)], "#f0732a")                    # U2 VCCB 3.3 V
    wire(ax, [(X(12), ROWS["j"]), (X(12.4), BOT_M)], "#1a9e9e")                # U2 /OE -> GND
    # ground bridge top rail -> col 1 -> bottom rail
    wire(ax, [(X(1), TOP_M), (X(1), ROWS["a"])], "#f0732a")
    wire(ax, [(X(1), ROWS["e"]), (X(1), ROWS["f"])], "#f0732a")
    wire(ax, [(X(1), ROWS["j"]), (X(1), BOT_M)], "#e8c51c")
    label(ax, X(1) + 0.9, 9.5, "GND bridge\n(top - rail ->\ncol 1 -> bottom - rail)", C_GND, ha="left", fs=7)
    # hidden / assumed
    wire(ax, [(X(17), ROWS["a"]), (X(17), TOP_M)], C_UNK, lw=1.6, ls="--")
    label(ax, X(17) + 0.3, 16.75, "U1 /OE -> GND ?", C_UNK, ha="left", fs=7)
    wire(ax, [(X(12), ROWS["a"]), (X(12), TOP_M)], C_UNK, lw=1.6, ls="--")
    label(ax, X(12) + 0.3, 16.75, "U2 GND ?", C_UNK, ha="left", fs=7)

    # supply in from the cable bundle
    wire(ax, [(32.6, 21.5), (X(2), TOP_P)], "#d62728")
    wire(ax, [(32.9, 21.0), (X(4), TOP_M)], "#1a9e9e")
    label(ax, 31.2, 20.2, "0.9 V (red) + GND (teal)\nto the shifter rail", C_PWR, ha="left", fs=7.5)

    # ---------------- supplies and meter ----------------
    ax.add_patch(FancyBboxPatch((31.0, 23.0), 7.6, 4.4, boxstyle="round,pad=0.1", fc="#fdecea", ec=C_PWR, lw=1.2))
    ax.text(34.8, 26.9, "Siglent SPD3303X-E", ha="center", fontsize=11, fontweight="bold")
    ax.text(34.8, 26.4, "TCPIP::192.168.169.101, floating outputs\nno OVP/OCP: CC 10 mA + software watchdog",
            ha="center", va="top", fontsize=7.5, color="#333")
    # output terminals: CH1 on the bottom edge, CH2 on the top edge of the box
    c1, c2 = (32.8, 23.0), (37.0, 27.4)
    ax.text(c1[0] + 0.4, 23.5, "CH1  0.9 V  (CC 10 mA)", fontsize=9.5, color=C_PWR, fontweight="bold", va="center")
    ax.text(31.4, 24.9, "CH2  OFF, not connected", fontsize=8,
            color="#888", fontweight="bold", va="center", ha="left")
    # CH1 split: one branch to the breadboard 0.9 V rail, one through the cryo cable to the chip VDD09
    sx, sy = c1[0], 22.2
    wire(ax, [c1, (sx, sy)], "#d62728")
    wire(ax, [(sx, sy), (32.6, 21.5)], "#d62728")
    wire(ax, [(sx, sy), (30.0, sy), (30.0, 29.0), (23.6, 29.0), (23.6, 23.6 + DY)], "#d62728")
    ax.add_patch(Circle((sx, sy), 0.28, fc="#d62728", ec="k", lw=1, zorder=8))
    label(ax, sx + 0.5, sy - 0.05, "CH1 split", "#d62728", ha="left", fs=8.5)
    # VDD18 from a 1.5 V cell (replaces Siglent CH2)
    bx, by = 34.0, 28.9                                       # battery centre, + plate on the left
    ax.plot([bx - 0.15] * 2, [by - 0.55, by + 0.55], color="k", lw=3, zorder=6)      # long plate (+)
    ax.plot([bx + 0.15] * 2, [by - 0.28, by + 0.28], color="k", lw=6, zorder=6)      # short plate (-)
    ax.text(bx - 0.45, by + 0.45, "+", fontsize=14, fontweight="bold", ha="center", color="#d35400")
    ax.text(bx + 0.45, by + 0.45, "-", fontsize=16, fontweight="bold", ha="center")
    wire(ax, [(bx - 0.15, by), (31.0, by), (31.0, 29.6), (25.4, 29.6), (25.4, 23.6 + DY)], "#ff7f0e")
    gx = bx + 1.6
    ax.plot([bx + 0.15, gx, gx], [by, by, by - 0.6], color="k", lw=2.6, zorder=4)
    for k, w in enumerate((0.5, 0.33, 0.16)):
        ax.plot([gx - w, gx + w], [by - 0.6 - 0.18 * k] * 2, color="k", lw=2)
    ax.text(gx + 0.8, by - 0.5, "chip GND\n(SMA shield)", fontsize=7.5, va="center", ha="left")
    ax.text(bx, by + 1.05, "VDD18: 1.5 V alkaline cell", fontsize=10, fontweight="bold", ha="center",
            color="#d35400")
    ax.text(31.5, by - 0.2, "DAC full scale\n1.593 V measured\nSiglent CH2 off", fontsize=7.5, ha="left",
            va="top", color="#d35400")
    label(ax, 29.3, 28.3, "SMA cables:\nVDD09, VDD18, DAC_ch0", "#555", fs=7.5)
    ax.add_patch(FancyBboxPatch((31.0, 30.6), 7.6, 1.6, boxstyle="round,pad=0.1", fc="#f1eaf7", ec="#7b4fa0", lw=1.2))
    ax.text(34.8, 31.4, "Keithley 2100\n(DAC_ch0, 10 V range, >10 GOhm)", ha="center", va="center", fontsize=8)
    wire(ax, [(27.1, 24.5 + DY), (27.1, 31.4), (31.0, 31.4)], "#7b4fa0")
    label(ax, 31.8, 13.5,
          "VDD18 = 1.5 V battery (Siglent CH2 off).\nNOTE: chip VDD09 and the 0.9 V level-shifter rail\n(U1 VCCB, U2 VCCA) are split from ONE supply\n"
          "output: Siglent CH1 (0.9 V, CC 10 mA).\nVDD09, VDD18 and DAC_ch0 go through SMA cables,\nnot the cryo D-sub cables.\nCH1 current = chip core + both shifters' 0.9 V side.",
          "#b03a2e", ha="left", fs=9)

    # DAC signals
    wire(ax, [(db[8][1], 23.6), (db[8][1], 20.5), (X(30), 20.5), (X(30), TOP_M)], "#7b4fa0")
    label(ax, X(30) + 0.2, 19.9, "pin 8 buffer_en -> GND", "#7b4fa0", ha="left")
    for pin, col, c in ((9, 22, "#9a9a9a"), (10, 21, "#9a9a9a"), (11, 20, "#9a9a9a"), (12, 11, "#222222")):
        x0 = db[pin][1]
        wire(ax, [(x0, 23.6), (x0, 22.2 - 0.25 * (pin - 9)), (X(col), 22.2 - 0.25 * (pin - 9)), (X(col), ROWS["a"])],
             c, ls="-" if pin == 12 else (0, (4, 1.5)))
    label(ax, X(25.5), 21.2, "pins 9/10/11 -> cols 22/21/20\n(under the tape tag: inferred)", "#666", fs=7)

    # loopback inputs of U2 (A7 col 10, A5 col 8): look unconnected
    for col in (10, 8):
        ax.add_patch(Circle((X(col), ROWS["a"]), 0.25, fc="none", ec="#e67e22", lw=1.5, ls="--", zorder=5))
    label(ax, X(9), ROWS["b"] - 0.05, "A7/A5 (clk_ret/en_ret)\nfloating?", "#e67e22", fs=7)

    # ---------------- XEM7001 JP2 ----------------
    ax.add_patch(Rectangle((X(3) - 24.7, JP2_EVEN - 2.0), 25.4, 4.3, fc="#1f4d2b", ec="k", lw=1, zorder=0))
    ax.text(X(3) + 1.0, (JP2_ODD + JP2_EVEN) / 2, "JP2", ha="left", va="center", fontsize=13,
            fontweight="bold", color="k")
    fpga_sig = {39: "scan_in", 37: "scan_clk", 35: "scan_en", 17: "scan_out", 15: "clk_ret", 13: "en_ret"}
    for pin in range(1, 51):
        x, y = JP2_X(pin), JP2_ODD if pin % 2 else JP2_EVEN
        ball = JP2[pin - 1]
        used = pin in fpga_sig or pin in (1, 2, 9, 10, 49, 50)
        fc = "#5fd38d" if pin in fpga_sig else ("#ffb3a7" if ball == "3V3" else "#cccccc" if ball == "GND" else "white")
        if pin == 1:
            ax.add_patch(Rectangle((x - 0.25, y - 0.25), 0.5, 0.5, fc=fc, ec="k", lw=0.8, zorder=2))
        else:
            ax.add_patch(Circle((x, y), 0.25, fc=fc, ec="k", lw=0.8, zorder=2))
        txt = f"{pin}\n{ball.replace('SYSCLK', 'CLK')}"
        ax.text(x, y + 0.35 if pin % 2 else y - 0.35, txt if pin % 2 == 0 else "\n".join(txt.split("\n")[::-1]),
                ha="center", va="bottom" if pin % 2 else "top", fontsize=5.8,
                color="white" if not used else "#aaffcc", fontweight="bold" if used else "normal", zorder=7,
                bbox=dict(boxstyle="round,pad=0.06", fc="#1f4d2b", ec="none", alpha=0.9) if used else None)
    # FPGA <-> breadboard (blue jumpers, rails)
    for pin, col in ((39, 22), (37, 21), (35, 20), (17, 11), (15, 10), (13, 8)):
        wire(ax, [(X(col), ROWS["j"]), (X(col), BOT_M - 0.5), (JP2_X(pin), JP2_ODD + 0.9), (JP2_X(pin), JP2_ODD)], "#1f4fd6")
    wire(ax, [(JP2_X(9), JP2_ODD), (JP2_X(9) + 0.4, BOT_P)], "#e8c51c")
    wire(ax, [(JP2_X(1), JP2_ODD), (JP2_X(1) - 0.6, BOT_M)], "#f0732a")
    wire(ax, [(JP2_X(49), JP2_ODD), (JP2_X(49) + 1.0, BOT_M)], "#f0732a")
    ax.text(X(3) - 12, JP2_EVEN - 1.6, "XEM7001  (USB end on the left)   JP2: pin 1 = square pad on the right, "
            "odd row nearest the breadboard", ha="center", fontsize=9, color="white")

    # ---------------- signal table ----------------
    rows = [("scan_in", "9", "U1 A4 (5) -> B4 (16)", "22", "JP2-39", "T5"),
            ("scan_clk", "10", "U1 A5 (6) -> B5 (15)", "21", "JP2-37", "R5"),
            ("scan_en", "11", "U1 A6 (7) -> B6 (14)", "20", "JP2-35", "P5"),
            ("scan_out", "12", "U2 A8 (9) -> B8 (12)", "11", "JP2-17", "M4"),
            ("clk_ret (loopback)", "-", "U2 A7 (8) -> B7 (13)", "10", "JP2-15", "M2"),
            ("en_ret (loopback)", "-", "U2 A5 (6) -> B5 (15)", "8", "JP2-13", "L3"),
            ("buffer_en", "8", "- (to GND rail)", "rail", "-", "-")]
    hdr = ("signal", "DB25", "shifter: in -> out (pin)", "bb col", "FPGA", "ball")
    xs = (0.5, 6.0, 8.6, 15.8, 18.4, 21.4)
    y0 = -7.0
    for x, h in zip(xs, hdr):
        ax.text(x, y0, h, fontsize=9.5, fontweight="bold", va="center")
    for i, r in enumerate(rows):
        for x, v in zip(xs, r):
            ax.text(x, y0 - 0.75 * (i + 1), v, fontsize=9, va="center", color=C_SIG if i < 4 else "#333")
    ax.text(24.0, y0 - 0.2,
            "Supplies:  U1 VCCA = 3.3 V (col 26 j), VCCB = 0.9 V (col 26 a)\n"
            "               U2 VCCA = 0.9 V (col 3 a),  VCCB = 3.3 V (col 3 j)\n"
            "               U1 GND col 17 j, U2 /OE col 12 j -> bottom GND\n"
            "U2 B-side pins sit in the lower half, U2 A-side in the upper\n"
            "half of the same column (pin n and 21-n share a column).\n"
            "Dashed grey = hidden in the photo / inferred.",
            fontsize=8.5, va="top", color="#333")

    ax.set_xlim(-1.5, 41.5)
    ax.set_ylim(y0 - 6.2, 27.4 + DY)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Cryo-DAC setup, 4 K, VDD18 from a 1.5 V battery: DAC (cryo chamber) -> long cryo D-sub cables -> D-sub/BNC breakout -> level-shifter breadboard "
                 "-> XEM7001 JP2\n(breadboard / JP2 as in the 2026-10-30 photo; chain wiring as set up 11/05)", fontsize=13)
    out = "/home/electron/data/DAC_summary_11092026/wiring/dac_battery_wiring"
    os.makedirs(os.path.dirname(out), exist_ok=True)   # figures go in the data folder, not edes
    fig.savefig(out + ".png", dpi=170, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(out + ".png")


if __name__ == "__main__":
    main()
