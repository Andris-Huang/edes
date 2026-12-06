"""16-bit DAC ch0: code vs voltage, INL, DNL and reading noise from data/ch0_sweep16.npz.

Full scale = measured CH2 (1.8 V) supply, so LSB = VDD / 2**16 and the ideal output is
code * LSB. INL is shown against that ideal line and against the best-fit line; DNL is
(V[n+1] - V[n]) / LSB - 1 inside the dense windows around the major carries.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot, plot_ax

DATA, FIGS = '/home/electron/data/DAC_10292026/vdd_1p80/data/', '/home/electron/data/DAC_10292026/vdd_1p80/figures/'
NBITS = 16

big_plt_font()
D = np.load(DATA + 'ch0_sweep16.npz')
vdd = D['vdd'].mean()
lsb = vdd / 2**NBITS
codes, raw = D['coarse_codes'], D['coarse']
v, v_std = raw.mean(1), raw.std(1)

inl = (v - codes * lsb) / lsb
fit = np.polyfit(codes, v, 1)
inl_fit = (v - np.polyval(fit, codes)) / fit[0]
gain = (v[-1] - v[0]) / (codes[-1] * lsb)

centers = sorted(int(k[4:-6]) for k in D.files if k.startswith('win_') and k.endswith('_codes'))
win = {}
for c in centers:
    cc, vv = D[f'win_{c}_codes'], D[f'win_{c}_v'].mean(1)
    win[c] = (cc[:-1], np.diff(vv) / fit[0] - 1)

print(f'VDD (full scale) = {vdd:.4f} V (spread {np.ptp(D["vdd"])*1e3:.1f} mV over the run), LSB = {lsb*1e6:.2f} uV')
print(f'code 0: {v[0]*1e3:.3f} mV ({v[0]/lsb:+.1f} LSB) | code 0xFFFF: {v[-1]:.5f} V | gain vs VDD {100*(gain-1):+.2f} %')
print(f'best-fit line: {fit[0]/lsb:.5f} LSB/code, offset {fit[1]*1e3:+.3f} mV')
print(f'INL vs ideal (FS = VDD): {inl.min():+.1f} .. {inl.max():+.1f} LSB')
print(f'INL vs best-fit line: {inl_fit.min():+.2f} .. {inl_fit.max():+.2f} LSB')
print(f'monotonic over the coarse sweep: {bool(np.all(np.diff(v) > 0))}')
for c in centers:
    cc, dn = win[c]
    i = np.argmax(abs(dn))
    print(f'window 0x{c:04X}: DNL {dn.min():+.2f} .. {dn.max():+.2f} LSB, worst at step 0x{cc[i]:04X} -> 0x{cc[i]+1:04X}; '
          f'away from the carry rms {np.sqrt(np.mean(np.delete(dn, i)**2)):.2f} LSB')
print(f'per-point std of {raw.shape[1]} reads: median {np.median(v_std)*1e6:.1f} uV ({np.median(v_std)/lsb:.2f} LSB)')
nr = D['noise']
n = np.arange(nr.shape[1])
for W, r in zip(D['noise_codes'], nr):
    res = r - np.polyval(np.polyfit(n, r, 1), n)
    print(f'noise 0x{W:04X}: std {r.std()*1e6:6.1f} uV, detrended {res.std()*1e6:6.1f} uV ({res.std()/lsb:.2f} LSB), '
          f'drift {np.polyfit(n, r, 1)[0]*len(n)*1e6:+7.1f} uV over {len(n)} reads')

# Figure 1: transfer curve and INL
fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
plot_ax(ax[0], codes, codes * lsb, '-', color='k', label=f'ideal (FS = VDD = {vdd:.3f} V)', zorder=1)
plot_ax(ax[0], codes, v, 'o', color='C0', ms=3, label='measured', zorder=2)
ax[0].set_ylabel('ch0 output (V)')
ax[0].set_title('DAC ch0 transfer curve (16 bit)')
plot_ax(ax[1], codes, inl, 'o-', color='C0', lw=1.2, ms=3, label='vs ideal (FS = VDD)')
plot_ax(ax[1], codes, inl_fit, 'o-', color='C1', lw=1.2, ms=3, label='vs best-fit line',
        xlabel='code', ylabel='INL (LSB)')
fig.tight_layout()
fig.savefig(FIGS + 'ch0_16b_transfer_inl.png', dpi=150)

# Figure 2: DNL around the major carries
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
for a, c, col in zip(ax.ravel(), centers, ('C0', 'C1', 'C2', 'C3')):
    cc, dn = win[c]
    plot_ax(a, cc - c, dn, 'o-', color=col, lw=1.2, xlabel=f'code - 0x{c:04X} (step n -> n+1)',
            ylabel='DNL (LSB)', title=f'DNL around 0x{c:04X}')
    a.axhline(0, color='k', lw=1, zorder=0)
fig.tight_layout()
fig.savefig(FIGS + 'ch0_16b_dnl.png', dpi=150)

# Figure 3: repeated reads of one code
fig, ax = plt.subplots(figsize=(10, 6))
for i, (W, r) in enumerate(zip(D['noise_codes'], nr)):
    plot_ax(ax, n, (r - r.mean()) * 1e6, '-', color=f'C{i}', lw=1.2, label=f'0x{W:04X}')
ax.set_xlabel('read # (NPLC 10)')
ax.set_ylabel('reading - mean (uV)')
ax.set_title(f'ch0 repeated reads, 1 LSB = {lsb*1e6:.1f} uV')
ax.legend()
fig.tight_layout()
fig.savefig(FIGS + 'ch0_16b_noise.png', dpi=150)
print('saved', FIGS + 'ch0_16b_transfer_inl.png', FIGS + 'ch0_16b_dnl.png', FIGS + 'ch0_16b_noise.png')
