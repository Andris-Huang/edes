"""11/08: worst-case INL / DNL of the cryo-DAC ch0 (4 K) vs VDD18, and the best VDD18.
    python vdd_opt_plot.py [--lo 0.9 --hi 1.3]

Uses every /home/electron/data/DAC_11072026/inl_vdd/vdd_*/ point (0.8 - 1.8 V coarse sweep of 11/07 + the 20 mV
fine steps 0.90 - 1.30 V of 11/08), analysed like compare_dacs.load (glitch reads excluded, undetected load
errors in the carry groups rebuilt):
  worst INL = max |INL| of the coarse sweep (every 1024 codes) vs its best-fit line
  worst DNL = max |DNL| over the 16 carry types (bit j carry steps, which include every major carry)
Best VDD18 (inside [lo, hi]) = the one with the smallest max(worst INL, worst DNL). Writes
figures/vdd_opt.png/pdf and figures/vdd_opt.json ({"best_vdd": ..., table}) for the Allan run.
"""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from compare_dacs import load

ROOT = '/home/electron/data/DAC_11072026/'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lo', type=float, default=0.9)
    ap.add_argument('--hi', type=float, default=1.3)
    a = ap.parse_args()
    big_plt_font()
    rows = []
    for f in sorted(glob.glob(ROOT + 'inl_vdd/vdd_*')):
        if not os.path.exists(f + '/data/ch0_carries.npz'):
            continue
        v = float(f.split('vdd_')[1].replace('p', '.'))
        d = load(f)
        rows.append(dict(vdd=v, inl=float(np.abs(d['inl']).max()), inl_lo=float(d['inl'].min()), inl_hi=float(d['inl'].max()),
                         dnl=float(np.nanmax(np.abs(d['dnl_j']))), dnl_bit=int(np.nanargmax(np.abs(d['dnl_j']))),
                         dnl15=float(d['dnl_j'][15]), sigma=float(np.median(d['sd']))))
    rows.sort(key=lambda r: r['vdd'])
    vv = np.array([r['vdd'] for r in rows])
    inl, dnl = np.array([r['inl'] for r in rows]), np.array([r['dnl'] for r in rows])
    score = np.maximum(inl, dnl)
    win = (vv >= a.lo - 1e-6) & (vv <= a.hi + 1e-6)
    ib = np.flatnonzero(win)[np.argmin(score[win])]
    best = float(vv[ib])
    for r, s in zip(rows, score):
        print(f'VDD18 {r["vdd"]:.2f} V: worst |INL| {r["inl"]:6.1f} LSB ({r["inl_lo"]:+.1f} .. {r["inl_hi"]:+.1f}), '
              f'worst |DNL| {r["dnl"]:6.1f} LSB (bit {r["dnl_bit"]}), bit-15 DNL {r["dnl15"]:+6.1f}, sigma {r["sigma"]:.2f} LSB'
              + ('   <-- best' if r['vdd'] == best else ''))

    fig, ax = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    plot_ax(ax[0], vv, inl, 'o-', color='C0', lw=1.2, ms=5, label='worst |INL| (coarse sweep vs best-fit line)')
    plot_ax(ax[0], vv, dnl, 's-', color='C1', lw=1.2, ms=5, label='worst |DNL| (over the 16 carry types)')
    ax[0].axvline(best, color='k', ls='--', lw=1)
    plot_ax(ax[0], [], [], ylabel='worst case (LSB)',
            title=f'4 K worst-case INL/DNL vs VDD18 (best {best:.2f} V: INL {inl[ib]:.1f}, DNL {dnl[ib]:.1f} LSB)')
    ax[0].set_yscale('log')
    ax[0].legend(fontsize=10)
    plot_ax(ax[1], vv, [r['dnl15'] for r in rows], 'o-', color='C2', lw=1.2, ms=5, label='bit-15 carry DNL (0x7FFF -> 0x8000)')
    plot_ax(ax[1], vv, [r['inl_hi'] for r in rows], '^-', color='C0', lw=1.2, ms=5, label='INL max')
    plot_ax(ax[1], vv, [r['inl_lo'] for r in rows], 'v-', color='C0', lw=1.2, ms=5, mfc='white', label='INL min')
    ax[1].axhline(0, color='k', lw=1)
    ax[1].axvline(best, color='k', ls='--', lw=1)
    plot_ax(ax[1], [], [], xlabel='VDD18 (V)', ylabel='signed (LSB)')
    ax[1].legend(fontsize=10)
    ax[1].text(0.99, 0.03, 'swept: VDD18 (20 mV steps 0.90-1.30 V, + 0.8, 1.4-1.8 V); fixed: VDD09 0.9 V, T = 4 K,\n'
               'scan_clk 1 kHz, 6 reads/code NPLC 10 (Keithley 2100); 1 LSB = VDD18 / $2^{16}$',
               transform=ax[1].transAxes, ha='right', va='bottom', fontsize=9,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    os.makedirs(ROOT + 'figures', exist_ok=True)
    fig.savefig(ROOT + 'figures/vdd_opt.png', dpi=150); fig.savefig(ROOT + 'figures/vdd_opt.pdf')
    json.dump(dict(best_vdd=best, criterion='min over VDD18 in [lo, hi] of max(worst |INL|, worst |DNL|)',
                   lo=a.lo, hi=a.hi, rows=rows), open(ROOT + 'figures/vdd_opt.json', 'w'), indent=1)
    print('best VDD18', best, '-> saved', ROOT + 'figures/vdd_opt.png')


if __name__ == '__main__':
    main()
