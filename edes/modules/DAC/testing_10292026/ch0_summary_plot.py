"""Three-row summary of DAC ch0 (LSB = VDD / 2**16, full scale = the 1.8 V supply).

(1) Transfer function: mean of the readings at each measured code (ch0_sweep16.npz), +-1 std
    of those readings shaded.
(2) DNL at every code. The step n -> n+1 switches on bit j = number of trailing ones of n, so
    in a binary-weighted DAC its DNL depends only on j; each j was measured directly at up to
    three places (ch0_carries.npz). Line = mean per j, shading = spread between places; the
    dense-window measurements are overlaid, insets zoom on the two worst carries.
(3) INL at every code = running sum of that DNL against its best-fit line, with the measured
    sweep (against its own best-fit line) overlaid.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from ch0_clean import coarse_mask, read_mask, masked_stats

OUT = os.path.join('/home/electron/data/DAC_10292026', sys.argv[1] if len(sys.argv) > 1 else 'vdd_1p80')   # one folder per DAC supply voltage
DATA, FIGS = f'{OUT}/data/', f'{OUT}/figures/'

big_plt_font()
S = np.load(DATA + 'ch0_sweep16.npz')
C = np.load(DATA + 'ch0_carries.npz')
vdd = C['vdd'].mean()
lsb = vdd / 2**16
# optional (11/07, Zotino comparison): output offset at code 0 and a device name; 'vdd' = full-scale range
OFF = float(S['v_offset']) if 'v_offset' in S.files else 0.0
NAME = str(S['name']) if 'name' in S.files else 'DAC ch0'
FS_TXT = 'VDD' if 'v_offset' not in S.files else 'FSR'

means = masked_stats(C['reads'], read_mask(C['reads'], lsb))[0]   # (groups, 4): V(n-1), V(n), V(n+1), V(n+2)
step_dnl = (means[:, 2] - means[:, 1]) / lsb - 1
dnl_j = np.array([step_dnl[C['j'] == j].mean() for j in range(16)])
lo_j = np.array([step_dnl[C['j'] == j].min() for j in range(16)])
hi_j = np.array([step_dnl[C['j'] == j].max() for j in range(16)])

n = np.arange(2**16 - 1)
trailing = np.zeros_like(n)
m = n.copy()
while np.any(m & 1):
    one = (m & 1).astype(bool)
    trailing[one] += 1
    m = np.where(one, m >> 1, m)
dnl = dnl_j[trailing]

allc = np.arange(2**16)
v_model = np.r_[0, np.cumsum((dnl + 1) * lsb)]      # output relative to code 0
fit_m = np.polyfit(allc, v_model, 1)
inl_model = (v_model - np.polyval(fit_m, allc)) / lsb

codes, raw = S['coarse_codes'], S['coarse']
good = coarse_mask(codes, raw, lsb)                 # load glitches excluded
v, sd = masked_stats(raw, good)
bad_reads = ~good
ok = good.any(1)
codes, raw, v, sd = codes[ok], raw[ok], v[ok], sd[ok]
fit_s = np.polyfit(codes, v, 1)
inl_meas = (v - np.polyval(fit_s, codes)) / lsb
inl_ideal = (v - OFF - codes * lsb) / lsb

centers = sorted(int(k[4:-6]) for k in S.files if k.startswith('win_') and k.endswith('_codes'))
win_good = {c: read_mask(S[f'win_{c}_v'], lsb) for c in centers}
meas = {c: (S[f'win_{c}_codes'][:-1], np.diff(masked_stats(S[f'win_{c}_v'], win_good[c])[0]) / lsb - 1) for c in centers}
n_glitch = int(bad_reads.sum() + sum((~win_good[c]).sum() for c in centers) + (~read_mask(C['reads'], lsb)).sum())
print(f'{n_glitch} glitched reads excluded (coarse codes: '
      f'{", ".join(hex(x) for x in S["coarse_codes"][bad_reads.any(1)]) or "none"})')

# the two worst carry types, each shown at its first measured position
worst_j = np.argsort(dnl_j)[:2]
worst = sorted(int(C['n'][C['j'] == j][0]) for j in worst_j)

# normal DNL: steps that are not a major carry (bit 0..8 switching on, 99.8 % of codes);
# from the carry measurement and, independently, from the dense windows away from the carry
normal = trailing <= 8
win_normal = np.concatenate([meas[c][1][meas[c][0] != c - 1] for c in centers])
lsb_txt = f'1 LSB = {FS_TXT} / $2^{{16}}$ = {lsb*1e6:.1f} $\\mu$V'
print(f'normal DNL (bits 0-8): {dnl_j[:9].min():+.2f} .. {dnl_j[:9].max():+.2f} LSB per carry type; '
      f'dense windows away from the carry: rms {np.sqrt(np.mean(win_normal**2)):.2f}, '
      f'range {win_normal.min():+.2f} .. {win_normal.max():+.2f} LSB')
print(f'VDD = {vdd:.4f} V, LSB = {lsb*1e6:.2f} uV')
for j in range(16):
    pts = ', '.join(f'0x{x:04X}: {y:+.2f}' for x, y in zip(C['n'][C['j'] == j], step_dnl[C['j'] == j]))
    print(f'j={j:2d}: DNL mean {dnl_j[j]:+7.2f} LSB  ({pts})')
print(f'DNL range {dnl.min():+.2f} .. {dnl.max():+.2f} LSB; |DNL| < 1 for {np.mean(np.abs(dnl) < 1)*100:.2f} % of codes')
print(f'INL vs best-fit line: from DNL {inl_model.min():+.2f} .. {inl_model.max():+.2f} LSB, '
      f'measured sweep {inl_meas.min():+.2f} .. {inl_meas.max():+.2f} LSB; '
      f'vs FS = VDD line (measured) {inl_ideal.min():+.0f} .. {inl_ideal.max():+.0f} LSB')

fig, ax = plt.subplots(3, 1, figsize=(12, 15), gridspec_kw={'height_ratios': [1, 1.2, 1]})

a = ax[0]
plot_ax(a, codes, OFF + codes * lsb, '--', color='k', lw=1.5, label=f'ideal, FS = {FS_TXT} = {vdd:.3f} V', zorder=1)
a.fill_between(codes, v - sd, v + sd, color='C0', alpha=0.35, lw=0, zorder=2)
plot_ax(a, codes, v, 'o-', color='C0', lw=1.2, ms=3, zorder=3,
        label=f'measured, mean of {raw.shape[1]} reads, $\\pm1\\sigma$ shaded '
              f'($\\sigma$ = {np.median(sd)*1e6:.0f} $\\mu$V = {np.median(sd)/lsb:.2f} LSB)',
        xlabel='code', ylabel='ch0 output (V)', title=f'{NAME} transfer function, {FS_TXT} = {vdd:.3f} V')
if bad_reads.any():
    bi, bj = np.nonzero(bad_reads)
    plot_ax(a, S['coarse_codes'][bi], S['coarse'][bi, bj], 'x', color='C1', ms=6, zorder=4,
            label=f'load glitch, excluded ({n_glitch} of all reads)',
            xlabel='code', ylabel='ch0 output (V)', title=f'{NAME} transfer function, {FS_TXT} = {vdd:.3f} V')
a.set_xlim(0, 2**16)

a = ax[1]
plot_ax(a, n, dnl, '-', color='C0', lw=0.8, label='every code, from measured carry DNL', zorder=2)
for c in centers:
    cc, dm = meas[c]
    plot_ax(a, cc, dm, 'o', color='C3', ms=3, zorder=3, label='measured, dense windows' if c == centers[0] else None)
a.axhline(0, color='k', lw=1, zorder=1)
a.set_xlim(0, 2**16)
lo = min(dnl.min(), min(meas[c][1].min() for c in centers))
a.set_ylim(lo * 1.15, -lo * 1.3)                    # empty upper half holds the insets
plot_ax(a, [], [], xlabel='code n (step n -> n+1)', ylabel='DNL (LSB)', title='DNL at every code')
for x0, idx in zip((0.05, 0.56), worst):
    ins = a.inset_axes([x0, 0.57, 0.39, 0.38])
    sl = slice(max(idx - 12, 0), idx + 13)
    ins.fill_between(n[sl], lo_j[trailing[sl]], hi_j[trailing[sl]], color='C0', alpha=0.3, lw=0)
    plot_ax(ins, n[sl], dnl[sl], 'o-', color='C0', lw=1, ms=3)
    c = min(centers, key=lambda c: abs(c - idx))
    cc, dm = meas[c]
    near = np.abs(cc - idx) <= 12
    if near.any():
        plot_ax(ins, cc[near], dm[near], 'o', color='C3', ms=3)
    ins.axhline(0, color='k', lw=0.8)
    ins.set_title(f'0x{idx:04X} -> 0x{idx+1:04X}: {dnl[idx]:+.1f} LSB', fontsize=11)
    ins.set_xticks([idx - 10, idx, idx + 10])
    ins.set_xticklabels([f'0x{x:04X}' for x in (idx - 10, idx, idx + 10)])
    ins.tick_params(labelsize=10)
    a.indicate_inset_zoom(ins, edgecolor='0.4')
a.legend(loc='lower left', fontsize=11)
a.text(0.99, 0.03,
       f'{lsb_txt}\n'
       f'normal steps (not a major carry, {normal.mean()*100:.1f} % of codes):\n'
       f'  DNL {dnl_j[:9].min():+.1f} .. {dnl_j[:9].max():+.1f} LSB (bits 0-8, mean per carry type)\n'
       f'  dense windows: rms {np.sqrt(np.mean(win_normal**2)):.2f} LSB, '
       f'{win_normal.min():+.1f} .. {win_normal.max():+.1f} LSB',
       transform=a.transAxes, ha='right', va='bottom', fontsize=10,
       bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9), zorder=5)

a = ax[2]
plot_ax(a, allc, inl_model, '-', color='C0', lw=0.8, label='every code, running sum of DNL', zorder=2)
plot_ax(a, codes, inl_meas, 'o', color='C3', ms=3, label=f'measured sweep (every {codes[1]-codes[0]} codes)', zorder=3,
        xlabel='code', ylabel='INL (LSB)',
        title=f'INL vs best-fit line   (vs FS = {FS_TXT} line: {inl_ideal.min():+.0f} .. {inl_ideal.max():+.0f} LSB, '
              f'gain {100*(fit_s[0]/lsb-1):+.1f} %)')
a.axhline(0, color='k', lw=1, zorder=1)
a.set_xlim(0, 2**16)
a.text(0.01, 0.97, lsb_txt, transform=a.transAxes, ha='left', va='top', fontsize=10,
       bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9), zorder=5)

fig.tight_layout()
fig.savefig(FIGS + 'ch0_summary.png', dpi=150)
fig.savefig(FIGS + 'ch0_summary.pdf')
print('saved', FIGS + 'ch0_summary.png', FIGS + 'ch0_summary.pdf')
