"""Compare DAC ch0 transfer functions at different DAC supply voltages (vdd_*/data/ch0_sweep16.npz).

Top: output vs code, mean of the readings at each code with +-1 std shaded, ideal lines
(FS = VDD) dashed. Bottom: the same normalized to VDD, to see whether the DAC scales with
its supply. Fixed: CH1 (core) 0.9 V, scan_clk 1 kHz, Keithley 10 V range >10 GOhm NPLC 10.
"""
import glob
import sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else '/home/electron/data/DAC_10292026/'   # folder holding vdd_*/
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from ch0_clean import coarse_mask, masked_stats

big_plt_font()
runs = []
for f in glob.glob(ROOT + 'vdd_*/data/ch0_sweep16.npz'):
    S = np.load(f)
    runs.append((S['vdd'].mean(), S))
runs.sort(key=lambda r: -r[0])

fig, ax = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
for i, (vdd, S) in enumerate(runs):
    codes, raw = S['coarse_codes'], S['coarse']
    lsb = vdd / 2**16
    good = coarse_mask(codes, raw, lsb)          # load glitches excluded
    v, sd = masked_stats(raw, good)
    ok = good.any(1)
    codes, v, sd = codes[ok], v[ok], sd[ok]
    fit = np.polyfit(codes, v, 1)
    inl = (v - np.polyval(fit, codes)) / lsb
    col = f'C{i}'
    print(f'VDD {vdd:.4f} V: code 0 {v[0]*1e3:.3f} mV, 0xFFFF {v[-1]:.5f} V, gain vs VDD {100*(fit[0]/lsb-1):+.2f} %, '
          f'offset {fit[1]*1e3:+.2f} mV, best-fit INL {inl.min():+.1f} .. {inl.max():+.1f} LSB, '
          f'sigma {np.median(sd)*1e6:.0f} uV = {np.median(sd)/lsb:.2f} LSB')
    plot_ax(ax[0], codes, codes * lsb, '--', color=col, lw=1.2, zorder=1)
    ax[0].fill_between(codes, v - sd, v + sd, color=col, alpha=0.35, lw=0, zorder=2)
    plot_ax(ax[0], codes, v, 'o-', color=col, lw=1.2, ms=3, zorder=3,
            label=f'VDD = {vdd:.3f} V: gain {100*(fit[0]/lsb-1):+.1f} %, INL {inl.min():+.0f}..{inl.max():+.0f} LSB')
    plot_ax(ax[1], codes, v / vdd, 'o-', color=col, lw=1.2, ms=3, label=f'VDD = {vdd:.3f} V')
plot_ax(ax[0], [], [], '--', color='k', lw=1.2, label='ideal, FS = VDD (dashed)',
        ylabel='ch0 output (V)', title='DAC ch0 transfer function vs DAC supply (CH1 core 0.9 V fixed)')
plot_ax(ax[1], codes, codes / 2**16, '--', color='k', lw=1.2, label='ideal', xlabel='code', ylabel='output / VDD',
        title='normalized to VDD')
ax[1].set_xlim(0, 2**16)
fig.tight_layout()
fig.savefig(ROOT + 'ch0_vdd_compare.png', dpi=150)
fig.savefig(ROOT + 'ch0_vdd_compare.pdf')
print('saved', ROOT + 'ch0_vdd_compare.png / .pdf')
