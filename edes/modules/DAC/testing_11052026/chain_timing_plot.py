"""Scan-chain fault, 2026-11-05: errors vs scan_clk rate (chain vs FPGA-side loopback, no chip or cryo cable) and the bit-bang
readout of 1100 1100 1100 1100 at each CH1 (core) voltage. Saves figures/chain_timing.png."""
import os, re
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/home/electron/data/DAC_11052026/'
DATA, FIGS = ROOT + 'data/', ROOT + 'figures/'
os.makedirs(FIGS, exist_ok=True)
big_plt_font()

# (a) fraction of bits wrong vs scan_clk rate
walk = [tuple(map(int, m)) for m in re.findall(r'errs (\d+), (\d+)', open(DATA + 'chain_walk.log').read())]
f_walk = np.array([400, 1e3, 1e4])
rand_b = np.array([np.mean(w) for w in walk]) / 128                 # random pattern (seed 1), two loads each
f_fw = np.array([366.2, 1e3])
rand_a = np.array([53, 53]) / 128                                   # random pattern (seed 11): slow_clk.log, check6.log
S = np.load(DATA + 'slow_clk.npz')
pat = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 0])
f_bb = np.array([1, 5])
bb = np.array([np.mean(S[f'out_{f}Hz'][117:125] != pat[:8]) for f in f_bb])   # first 8 bits were read out
L = np.load(DATA + 'cable_loopback3.npz')
f_lb = np.array([1e3, 1e4, 1e5])
lb = np.array([L[f'errs_{int(f)}'].sum() / L['sent'].size for f in f_lb])

# (b) bit-bang 1100x4 into a flushed chain, read after each rising edge; pattern reaches scan_out at clock 127
C = np.load(DATA + 'ch1_sweep.npz')
vs = ['0.80', '0.85', '0.90', '0.95', '1.00']
idx = np.arange(122, 140)                       # the readout stopped at clock 139
expect = np.zeros(160, int)
expect[127:143] = [1, 1, 0, 0] * 4

fig, ax = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1, 1.15]})
a = ax[0]
plot_ax(a, f_walk, rand_b, 'o-', color='C0', label='chain, random pattern B (firmware shift)')
plot_ax(a, f_fw, rand_a, 's-', color='C1', label='chain, random pattern A (firmware shift)')
plot_ax(a, f_bb, bb, 'D-', color='C2', label='chain, 11001011.. (bit-bang)')
plot_ax(a, f_lb, lb, 'v-', color='C3', label='FPGA loopback, bypasses chip and cryo cable (8 patterns)',
        xlabel='scan_clk rate (Hz)', ylabel='fraction of bits wrong',
        title='(a) errors do not depend on clock rate')
a.axhline(0.5, color='k', ls='--', lw=1)
a.text(1.3, 0.52, 'random guess', fontsize=11)
a.set_xscale('log')
a.set_ylim(-0.05, 0.75)
a.legend(fontsize=11, loc='upper right')
a.text(0.03, 0.03, 'CH1 = 0.90 V, CH2 off\nswept: scan_clk rate (1 Hz - 100 kHz)',
       transform=a.transAxes, fontsize=11, va='bottom', bbox=dict(boxstyle='round', fc='white', ec='0.6'))

a = ax[1]
step = 1.6
plot_ax(a, idx, expect[idx] + len(vs) * step, '-', color='k', drawstyle='steps-post')
for i, v in enumerate(vs):
    y = C[f'bitbang_{v}'][idx]
    off = (len(vs) - 1 - i) * step
    plot_ax(a, idx, y + off, '-', color=f'C{i}', drawstyle='steps-post')
    a.text(idx[-1] + 0.5, off + 0.3, f'CH1 {v} V', color=f'C{i}', fontsize=12)
a.text(idx[-1] + 0.5, len(vs) * step + 0.3, 'sent', fontsize=12)
a.set_yticks([])
a.set_xlim(idx[0], idx[-1] + 4)
a.set_ylim(-0.3, len(vs) * step + 2.6)
a.set_xticks(np.arange(122, 140, 2))
plot_ax(a, [], [], xlabel='scan_clk edge # (scan_out read after each rising edge)',
        title='(b) readout of 1100 1100 1100 1100 vs core supply')
a.text(0.02, 0.98, 'bit-bang, ~2 ms per clock phase, CH2 off\nswept: CH1 (core) voltage',
       transform=a.transAxes, fontsize=11, va='top', bbox=dict(boxstyle='round', fc='white', ec='0.6'))

fig.suptitle('Cryo-DAC scan chain, 2026-11-05: corruption independent of clock rate, dependent on core VDD', fontsize=15)
fig.tight_layout()
fig.savefig(FIGS + 'chain_timing.png', dpi=150)
print('saved', FIGS + 'chain_timing.png')
print('chain error fractions: B', rand_b, 'A', rand_a, 'bit-bang', bb, '| loopback', lb)
if matplotlib.get_backend().lower() == 'tkagg':
    plt.show()
