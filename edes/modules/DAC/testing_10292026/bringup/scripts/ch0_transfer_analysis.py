"""Plot DAC ch0 code vs voltage and compute DNL/INL from data/ch0_transfer.npz.

Full scale = measured CH2 (1.8 V) supply voltage, so the ideal LSB is VDD / 2**15 and the
ideal output is code * LSB. INL is reported against that ideal line; DNL is
(V[n+1] - V[n]) / LSB - 1, measured directly in the dense windows and, at every major
carry 2**k - 1 -> 2**k, from the single-bit weights (assumes the bits superpose).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot, plot_ax

DATA, FIGS = '/home/electron/data/DAC_10292026/bringup/data/', '/home/electron/data/DAC_10292026/bringup/figures/'
NBITS = 15

big_plt_font()
D = np.load(DATA + 'ch0_transfer.npz')
vdd = D['vdd'].mean()
lsb = vdd / 2**NBITS
codes, v = D['coarse_codes'], D['coarse'][:, 0]
v0, vfs = D['zero'][0], D['full'][0]
# In the 2026-10-29 sweep the output sat near 0 V (or at a stale value) below ~code 10500;
# INL is computed only where the output tracked the code
ok = np.abs(v - codes * lsb) < 0.05
first_ok = codes[ok & (codes > 1000)].min()
ok &= codes >= first_ok

inl = (v - codes * lsb) / lsb
# best-fit-line INL over the working region (offset and gain removed), for reference
fit = np.polyfit(codes[ok], v[ok], 1)
inl_fit = (v - np.polyval(fit, codes)) / fit[0]

w = D['bits'][:, 0] - v0                       # weight of each bit alone
carry_dnl = np.array([(w[k] - w[:k].sum()) / lsb - 1 for k in range(1, NBITS)])

wins = sorted(int(k[4:-6]) for k in D.files if k.startswith('win_') and k.endswith('_codes'))
win_dnl = {}
for lo in wins:
    # drop the first point: it still carries the 64-code approach step
    c, vv = D[f'win_{lo}_codes'][1:], D[f'win_{lo}_v'][1:, 0]
    win_dnl[lo] = (c[:-1], np.diff(vv) / lsb - 1)

print(f'VDD (full scale) = {vdd:.4f} V, ideal LSB = {lsb*1e6:.2f} uV')
print(f'zero-code output {v0*1e3:.3f} mV ({v0/lsb:+.1f} LSB), code 0x7FFF {vfs:.5f} V '
      f'(gain error vs VDD {(vfs - v0) / (vdd * (2**NBITS - 1) / 2**NBITS) * 100 - 100:+.2f} %)')
print(f'output with enable bit cleared: {D["disabled"][0]*1e3:.3f} mV')
print(f'reading noise (std of 4 reads): median {np.median(D["coarse"][:, 1])*1e6:.2f} uV')
print(f'working region: code >= {first_ok}; {(~ok).sum()} of {len(codes)} coarse points excluded')
print(f'best-fit slope {fit[0]/lsb:.4f} LSB/code, offset {fit[1]*1e3:+.2f} mV')
print(f'INL vs ideal (working region): {inl[ok].min():+.1f} .. {inl[ok].max():+.1f} LSB; '
      f'best-fit INL {inl_fit[ok].min():+.2f} .. {inl_fit[ok].max():+.2f} LSB')
print('major-carry DNL (LSB):', ', '.join(f'2^{k}: {x:+.2f}' for k, x in zip(range(1, NBITS), carry_dnl)))
for lo in wins:
    c, dn = win_dnl[lo]
    print(f'window {lo}-{lo+len(c)}: DNL {dn.min():+.2f} .. {dn.max():+.2f} LSB, worst at code {c[np.argmax(abs(dn))]}')

# Figure 1: transfer curve and INL
fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
plot_ax(ax[0], codes, codes * lsb, '-', color='k', label=f'ideal (FS = VDD = {vdd:.3f} V)', zorder=1)
plot_ax(ax[0], codes[ok], v[ok], 'o', color='C0', ms=3, label='measured', zorder=2)
plot_ax(ax[0], codes[~ok], v[~ok], 'x', color='C3', ms=5, label='measured, output not tracking', zorder=2)
ax[0].set_ylabel('ch0 output (V)')
ax[0].set_title('DAC ch0 transfer curve')
plot_ax(ax[1], codes[ok], inl[ok], 'o-', color='C0', lw=1.2, ms=3, label='vs ideal (FS = VDD)')
plot_ax(ax[1], codes[ok], inl_fit[ok], 'o-', color='C1', lw=1.2, ms=3, label='vs best-fit line',
        xlabel='code (15 bit)', ylabel='INL (LSB)')
ax[1].set_xlim(ax[0].get_xlim())
fig.tight_layout()
fig.savefig(FIGS + 'ch0_transfer_inl.png', dpi=150)

# Figure 2: DNL
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax = ax.ravel()
plot_ax(ax[0], np.arange(1, NBITS), carry_dnl, 'o-', color='C0',
        xlabel='carry into bit k (code 2^k - 1 -> 2^k)', ylabel='DNL (LSB)', title='Major-carry DNL from bit weights')
for a, lo, col in zip(ax[1:], wins, ('C1', 'C2', 'C3')):
    c, dn = win_dnl[lo]
    plot_ax(a, c, dn, 'o-', color=col, lw=1.2, xlabel='code n (step n -> n+1)', ylabel='DNL (LSB)',
            title=f'Measured DNL around {lo + 16}')
for a in ax:
    a.axhline(0, color='k', lw=1, zorder=0)
fig.tight_layout()
fig.savefig(FIGS + 'ch0_dnl.png', dpi=150)
print('saved', FIGS + 'ch0_transfer_inl.png', FIGS + 'ch0_dnl.png')
