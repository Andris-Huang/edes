"""python chain_repeat_sweep_plot.py [1kHz|10kHz]: plot chain_repeat_sweep_<tag>.npz (11/06): (a) per-bit error probability over the repeated random pattern,
(b) bit-error fraction vs VDD09. Saves figures/chain_repeat_sweep_<tag>.png in /home/electron/data/DAC_11062026/."""
import os, sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax, plot_ax_errbar

ROOT = '/home/electron/data/DAC_11062026/'
FIGS = ROOT + 'figures/'
os.makedirs(FIGS, exist_ok=True)
big_plt_font()
TAG = sys.argv[1] if len(sys.argv) > 1 else '10kHz'
R = np.load(ROOT + f'data/chain_repeat_sweep_{TAG}.npz')
CLK = f"{float(R['scan_clk'])/1e3:g} kHz" if 'scan_clk' in R else '10 kHz'

fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
a = ax[0]
pat, back = R['repeat_pattern'], R['repeat_back']
p_err = (back != pat).mean(0)
n_uniq = len(np.unique(back, axis=0))
plot_ax(a, np.arange(128), p_err, 'o', color='C0', ms=4,
        xlabel='bit position in the load (0 = shifted first)', ylabel='P(readback bit wrong)',
        title=f'(a) same pattern x{len(back)}: {n_uniq} distinct readbacks')
a.set_ylim(-0.05, 1.05)
a.text(0.02, 0.5, f'VDD09 = 0.90 V, VDD18 off, scan_clk {CLK}\nfixed: random pattern (seed 11)\n'
       f'{(p_err == 0).sum()} bits always right, {(p_err == 1).sum()} always wrong,\n'
       f'{((p_err > 0) & (p_err < 1)).sum()} vary between loads',
       transform=a.transAxes, fontsize=11, va='center', bbox=dict(boxstyle='round', fc='white', ec='0.6'))

a = ax[1]
v, err = R['sweep_vread'], R['sweep_err'] / 128
o = np.argsort(v)
plot_ax_errbar(a, v[o], err[o].mean(1), err[o].std(1), fmt='o-', color='C0', ms=4, capsize=3,
               xlabel='VDD09 measured (V)', ylabel='fraction of bits wrong', title='(b) bit errors vs core supply')
a.axhline(0.5, color='k', ls='--', lw=1)
a.text(v.min(), 0.51, 'random guess', fontsize=11, va='bottom')
a.set_ylim(-0.02, max(0.6, err.max() + 0.05))
a.text(0.02, 0.03, f'swept: VDD09 in 10 mV steps\nfixed: VDD18 off, scan_clk {CLK}\n'
       f'{err.shape[1]} random patterns per point, mean $\\pm$1 std',
       transform=a.transAxes, fontsize=11, va='bottom', bbox=dict(boxstyle='round', fc='white', ec='0.6'))
fig.suptitle(f'Cryo-DAC scan chain, 2026-11-06 (RT), scan_clk {CLK}', fontsize=15)
fig.tight_layout()
fig.savefig(FIGS + f'chain_repeat_sweep_{TAG}.png', dpi=150)
print('saved', FIGS + f'chain_repeat_sweep_{TAG}.png')
if matplotlib.get_backend().lower() == 'tkagg':
    plt.show()
