"""11/08: three-row summary of the battery-powered cryo-DAC run, same layout as testing_10292026/ch0_summary_plot.py
(the Siglent plots): (1) transfer function +-1 sigma, (2) DNL at every code from the per-carry-bit DNL with insets on the
two largest carries, (3) INL at every code (running sum of that DNL) with the measured, drift-corrected coarse sweep.
Differences to the Siglent runs: no dense windows were measured; carry DNL from even codes only,
V(n+1) - V(n-1) - 2 LSB (odd codes shift VDD18 through the battery's source resistance); bit 0 from the chopped
n -> n+1 step. -> battery_vdd/figures/ch0_summary.png/pdf
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax

F = '/home/electron/data/DAC_11082026/battery_vdd'
big_plt_font()
S = np.load(F + '/data/ch0_sweep16.npz')
C = np.load(F + '/data/ch0_carries.npz')
vdd18 = S['vdd'].mean()
lsb = C['vdd'].mean() / 2**16
R = C['reads']                                          # (16, 4, cycles): n-1, n, n+1, n+2

dnl_j, lo_j, hi_j = np.zeros(16), np.zeros(16), np.zeros(16)
for g in range(16):
    x = (R[g, 2] - R[g, 1]) / lsb - 1 if g == 0 else (R[g, 2] - R[g, 0]) / lsb - 2
    x = x[np.abs(x - np.median(x)) < 5]
    dnl_j[g], lo_j[g], hi_j[g] = x.mean(), x.min(), x.max()

n = np.arange(2**16 - 1)
trailing = np.zeros_like(n); m = n.copy()
while np.any(m & 1):
    one = (m & 1).astype(bool); trailing[one] += 1; m = np.where(one, m >> 1, m)
dnl = dnl_j[trailing]
allc = np.arange(2**16)
v_model = np.r_[0, np.cumsum((dnl + 1) * lsb)]
inl_model = (v_model - np.polyval(np.polyfit(allc, v_model, 1), allc)) / lsb

codes, raw = S['coarse_codes'], S['coarse']
vck = S['vdd']; nc = len(codes)
vdd_i = np.interp(np.arange(nc), np.r_[-0.5, np.arange(0, nc, 4), nc], vck)
v = raw.mean(1) * vck.mean() / vdd_i                   # drift-corrected
sd = raw.std(1, ddof=1)
fit_s = np.polyfit(codes, v, 1)
inl_meas = (v - np.polyval(fit_s, codes)) / lsb
inl_ideal = (v - codes * lsb) / lsb
lsb_txt = f'1 LSB = VDD / $2^{{16}}$ = {lsb*1e6:.1f} $\\mu$V'
worst = sorted(int(C['n'][j]) for j in np.argsort(-np.abs(dnl_j))[:2])
normal = trailing <= 8
for j in range(16):
    print(f'j={j:2d}: DNL {dnl_j[j]:+7.2f} LSB ({lo_j[j]:+.2f} .. {hi_j[j]:+.2f})')
print(f'INL from DNL {inl_model.min():+.1f} .. {inl_model.max():+.1f}, measured {inl_meas.min():+.1f} .. {inl_meas.max():+.1f} LSB')

fig, ax = plt.subplots(3, 1, figsize=(12, 15), gridspec_kw={'height_ratios': [1, 1.2, 1]})
a = ax[0]
plot_ax(a, codes, codes * lsb, '--', color='k', lw=1.5, label=f'ideal, FS = VDD = {vdd18:.3f} V', zorder=1)
a.fill_between(codes, v - sd, v + sd, color='C0', alpha=0.35, lw=0, zorder=2)
plot_ax(a, codes, v, 'o-', color='C0', lw=1.2, ms=3, zorder=3,
        label=f'measured, mean of {raw.shape[1]} reads ({raw.shape[1]*int(S["navg"])}x average), $\\pm1\\sigma$ shaded '
              f'($\\sigma$ = {np.median(sd)*1e6:.1f} $\\mu$V = {np.median(sd)/lsb:.2f} LSB)',
        xlabel='code', ylabel='ch0 output (V)', title=f'DAC ch0 transfer function, VDD = {vdd18:.3f} V (battery)')
a.set_xlim(0, 2**16); a.legend(fontsize=11, loc='upper left')

a = ax[1]
plot_ax(a, n, dnl, '-', color='C0', lw=0.8, label='every code, from measured carry DNL (even codes)', zorder=2)
a.axhline(0, color='k', lw=1, zorder=1); a.set_xlim(0, 2**16)
top = max(dnl.max(), 1)
a.set_ylim(min(dnl.min(), -1) * 1.3, top * 2.3)
plot_ax(a, [], [], xlabel='code n (step n -> n+1)', ylabel='DNL (LSB)', title='DNL at every code')
for x0, idx in zip((0.05, 0.56), worst):
    ins = a.inset_axes([x0, 0.55, 0.39, 0.38])
    sl = slice(max(idx - 12, 0), idx + 13)
    ins.fill_between(n[sl], lo_j[trailing[sl]], hi_j[trailing[sl]], color='C0', alpha=0.3, lw=0)
    plot_ax(ins, n[sl], dnl[sl], 'o-', color='C0', lw=1, ms=3)
    ins.axhline(0, color='k', lw=0.8)
    ins.set_title(f'0x{idx:04X} -> 0x{idx+1:04X}: {dnl[idx]:+.1f} LSB', fontsize=11)
    ins.set_xticks([idx - 10, idx, idx + 10]); ins.set_xticklabels([f'0x{x:04X}' for x in (idx - 10, idx, idx + 10)])
    ins.tick_params(labelsize=10)
    a.indicate_inset_zoom(ins, edgecolor='0.4')
a.legend(loc='lower left', fontsize=11)
a.text(0.99, 0.03, f'{lsb_txt}\nnormal steps (not a major carry, {normal.mean()*100:.1f} % of codes):\n'
       f'  DNL {dnl_j[:9].min():+.1f} .. {dnl_j[:9].max():+.1f} LSB (bits 0-8, mean per carry type)\n'
       f'  carry DNL from even codes, 8 chop cycles; no dense windows',
       transform=a.transAxes, ha='right', va='bottom', fontsize=10,
       bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9), zorder=5)

a = ax[2]
plot_ax(a, allc, inl_model, '-', color='C0', lw=0.8, label='every code, running sum of DNL', zorder=2)
plot_ax(a, codes, inl_meas, 'o', color='C3', ms=3, label=f'measured sweep, drift-corrected (every {codes[1]-codes[0]} codes)',
        zorder=3, xlabel='code', ylabel='INL (LSB)',
        title=f'INL vs best-fit line   (vs FS = VDD line: {inl_ideal.min():+.0f} .. {inl_ideal.max():+.0f} LSB, '
              f'gain {100*(fit_s[0]/lsb-1):+.1f} %)')
a.axhline(0, color='k', lw=1, zorder=1); a.set_xlim(0, 2**16)
a.legend(fontsize=11, loc='upper right')
a.text(0.01, 0.97, lsb_txt, transform=a.transAxes, ha='left', va='top', fontsize=10,
       bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9), zorder=5)
fig.tight_layout()
fig.savefig(F + '/figures/ch0_summary.png', dpi=150); fig.savefig(F + '/figures/ch0_summary.pdf')
print('saved', F + '/figures/ch0_summary.png')
