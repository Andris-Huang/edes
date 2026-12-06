"""11/09: summary figures of all cryo-DAC ch0 tests (4 K), from the existing data (no hardware).
    python dac_summary.py   ->  /home/electron/data/DAC_summary_11092026/figures/

1_transfer_all_fs   transfer curves at every VDD18 (= full scale) of the 4 K Siglent sweep (11/07-08)
2_inl_dnl_vs_fs     INL (max/min vs best-fit line) and major-carry DNL vs full scale, battery point added
3_battery           battery VDD18 run (11/08): transfer curve, drift-corrected INL, carry DNL per bit
4_allan             Allan deviation at full scale: battery, Siglent, ARTIQ Zotino
Analysis = the 11/07-08 scripts (compare_dacs.load, battery_analysis, allan_compare), only re-plotted.
"""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for d in ('testing_10292026', 'testing_11072026', 'testing_11082026'):
    sys.path.insert(0, os.path.join(HERE, '..', d))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from ch0_clean import coarse_mask, masked_stats
from compare_dacs import load
from allan_fs import oadev

OUT = '/home/electron/data/DAC_summary_11092026/figures/'
SWEEP = '/home/electron/data/DAC_11072026/inl_vdd/'
BAT = '/home/electron/data/DAC_11082026/battery_vdd'
BOX = dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name + '.png', dpi=150); fig.savefig(OUT + name + '.pdf')
    print('saved', OUT + name + '.png')


def sweep_folders():
    return sorted(f for f in glob.glob(SWEEP + 'vdd_*') if os.path.exists(f + '/data/ch0_carries.npz'))


def battery():
    """battery run: transfer, drift-corrected INL, even-code carry DNL (as battery_analysis.py)."""
    S, C = np.load(BAT + '/data/ch0_sweep16.npz'), np.load(BAT + '/data/ch0_carries.npz')
    codes, raw, vdd = S['coarse_codes'], S['coarse'], S['vdd']
    n = len(codes)
    vdd_i = np.interp(np.arange(n), np.r_[-0.5, np.arange(0, n, 4), n], vdd)
    v = raw.mean(1) * vdd.mean() / vdd_i
    lsb = C['vdd'].mean() / 2**16
    p = np.polyfit(codes, v, 1)
    inl = (v - np.polyval(p, codes)) / lsb
    R = C['reads']
    dnl, err = np.zeros(16), np.zeros(16)
    for g in range(16):
        x = (R[g, 2] - R[g, 1]) / lsb - 1 if g == 0 else (R[g, 2] - R[g, 0]) / lsb - 2
        x = x[np.abs(x - np.median(x)) < 5]
        dnl[g], err[g] = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return dict(fs=float(vdd.mean()), lsb=lsb, codes=codes, v=v, sd=raw.std(1, ddof=1), navg=raw.shape[1] * int(S['navg']),
                inl=inl, dnl=dnl, err=err, gain=100 * (p[0] / lsb - 1), drift=np.ptp(vdd), cycles=R.shape[2])


def fig_transfer():
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    fol = sweep_folders()
    for i, f in enumerate(fol):
        S = np.load(f + '/data/ch0_sweep16.npz')
        fs = float(np.load(f + '/data/ch0_carries.npz')['vdd'].mean())
        codes, raw = S['coarse_codes'], S['coarse']
        good = coarse_mask(codes, raw, fs / 2**16)
        v = masked_stats(raw, good)[0]
        ok = good.any(1)
        plot_ax(ax, codes[ok], v[ok], ('-', '--', ':')[i // 10], color=f'C{i % 10}', lw=1.3,
                label=f'FS {fs:.2f} V, LSB {fs/2**16*1e6:.1f} $\\mu$V')
    plot_ax(ax, [], [], xlabel='code', ylabel='ch0 output (V)',
            title=f'cryo-DAC ch0 at 4 K: transfer curves at {len(fol)} full scales (FS = VDD18)')
    ax.set_xlim(0, 2**16)
    ax.legend(fontsize=7.5, ncol=3, loc='upper left')
    ax.text(0.99, 0.03, 'swept: code (every 1024) and VDD18 0.8-1.8 V (Siglent CH2); fixed: VDD09 0.9 V, T = 4 K,\n'
            'scan_clk 1 kHz, 6 reads/code NPLC 10, Keithley 2100 >10 G$\\Omega$; glitch reads excluded',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9, bbox=BOX)
    save(fig, '1_transfer_all_fs')


def fig_inl_dnl(B):
    D = {float(f.split('vdd_')[1].replace('p', '.')): load(f) for f in sweep_folders()}
    vv = np.array(sorted(D))
    lo = np.array([D[v]['inl'].min() for v in vv]); hi = np.array([D[v]['inl'].max() for v in vv])
    wd = np.array([np.nanmax(np.abs(D[v]['dnl_j'])) for v in vv])
    fig, ax = plt.subplots(2, 1, figsize=(11, 11), sharex=True)
    a = ax[0]
    a.fill_between(vv, lo, hi, color='C0', alpha=0.25, lw=0)
    plot_ax(a, vv, hi, 'o-', color='C0', ms=4, label='INL max / min (Siglent VDD18, shaded between)')
    plot_ax(a, vv, lo, 'o-', color='C0', ms=4)
    plot_ax(a, vv, wd, 's-', color='C1', ms=4, label='worst |DNL| (over the 16 carry types)')
    bw = np.abs(B['dnl']).max()
    plot_ax(a, [B['fs']] * 2, [B['inl'].min(), B['inl'].max()], '*', color='C3', ms=13,
            label=f'battery {B["fs"]:.3f} V: INL max / min (drift-corrected)')
    plot_ax(a, [B['fs']], [bw], 'P', color='C3', ms=11, label='battery: worst |DNL|')
    a.axhline(0, color='k', lw=1)
    k = np.argmin(np.maximum(np.maximum(-lo, hi), wd))
    a.axvline(vv[k], color='k', ls='--', lw=1)
    plot_ax(a, [], [], ylabel='LSB', title=f'cryo-DAC ch0 at 4 K: INL / DNL vs full scale '
            f'(best {vv[k]:.2f} V: |INL| {max(-lo[k], hi[k]):.1f}, |DNL| {wd[k]:.1f} LSB)')
    a.set_ylim(top=118)
    a.legend(fontsize=9, loc='upper center', ncol=2)
    a = ax[1]
    for c, j in enumerate((13, 14, 15)):
        plot_ax(a, vv, [D[v]['dnl_j'][j] for v in vv], 'o-', color=f'C{c}', ms=4,
                label=f'bit {j} carry (0x{2**j-1:04X} $\\to$ 0x{2**j:04X})')
        plot_ax(a, [B['fs']], [B['dnl'][j]], '*', color=f'C{c}', ms=13)
    plot_ax(a, vv, [np.abs(D[v]['dnl_j'][:13]).max() for v in vv], 's-', color='C4', ms=4, label='worst |DNL|, bits 0-12')
    plot_ax(a, [B['fs']], [np.abs(B['dnl'][:13]).max()], '*', color='C4', ms=13)
    a.axhline(0, color='k', lw=1); a.axvline(vv[k], color='k', ls='--', lw=1)
    plot_ax(a, [], [], '*', color='0.3', ms=13, label='stars: battery VDD18 run')
    plot_ax(a, [], [], xlabel='full scale = VDD18 (V)', ylabel='carry DNL (LSB)')
    a.legend(fontsize=9, loc='lower right', ncol=2)
    a.text(0.01, 0.97, 'swept: VDD18 (0.8, 0.90-1.30 V in 20 mV, 1.4-1.8 V); fixed: VDD09 0.9 V, T = 4 K, scan_clk 1 kHz;\n'
           'INL = coarse sweep (every 1024 codes) vs best-fit line; 1 LSB = VDD18 / $2^{16}$',
           transform=a.transAxes, ha='left', va='top', fontsize=9, bbox=BOX)
    save(fig, '2_inl_dnl_vs_fs')


def fig_battery(B):
    fig, ax = plt.subplots(3, 1, figsize=(11, 15))
    c, lsb = B['codes'], B['lsb']
    sd = np.median(B['sd'])
    plot_ax(ax[0], c, c * lsb, '--', color='k', lw=1.2, label='ideal: code / $2^{16}$ $\\times$ FS')
    plot_ax(ax[0], c, B['v'], 'o-', color='C0', ms=3, lw=1.2,
            label=f'measured, FS = {B["fs"]:.4f} V, LSB = {lsb*1e6:.1f} $\\mu$V ({B["navg"]}x avg), '
                  f'$\\sigma$ = {sd*1e6:.1f} $\\mu$V ({sd/lsb:.2f} LSB)',
            xlabel='code', ylabel='ch0 output (V)', title='cryo-DAC ch0 at 4 K, VDD18 from a 1.5 V alkaline cell')
    ax[0].set_xlim(0, 2**16); ax[0].legend(fontsize=10, loc='upper left')
    plot_ax(ax[1], c, B['inl'], 'o-', color='C0', ms=4, lw=1.2,
            label=f'drift-corrected (VDD18 moved {B["drift"]/lsb:.0f} LSB during the sweep), gain {B["gain"]:+.2f} %',
            xlabel='code', ylabel='INL vs best-fit line (LSB)',
            title=f'INL: {B["inl"].min():+.1f} .. {B["inl"].max():+.1f} LSB')
    ax[1].axhline(0, color='k', lw=1); ax[1].set_xlim(0, 2**16); ax[1].legend(fontsize=10, loc='upper left')
    jj = np.arange(16)
    ax[2].errorbar(jj, B['dnl'], yerr=B['err'], fmt='o', color='C0', ms=6, capsize=3,
                   label=f'even codes only, V(n+1) - V(n-1) - 2 LSB; {B["cycles"]} chop cycles (s.e.)')
    ax[2].axhline(0, color='k', lw=1); ax[2].set_xticks(jj)
    plot_ax(ax[2], [], [], xlabel='carry bit j (step to code m$\\cdot 2^{j+1} + 2^j$)', ylabel='carry DNL (LSB)',
            title=f'DNL per carry type: bits 0-12 {B["dnl"][:13].min():+.1f} .. {B["dnl"][:13].max():+.1f}, '
                  f'bit 15 {B["dnl"][15]:+.1f} LSB')
    ax[2].legend(fontsize=10, loc='upper left')
    ax[2].text(0.01, 0.6, f'fixed: VDD18 = battery ({B["fs"]:.4f} V), VDD09 0.9 V (Siglent CH1), T = 4 K, scan_clk 1 kHz;\n'
               'Keithley 2100 10 V range, NPLC 10 + repeating filter x10; FS read at 0xFFFE every 4 codes',
               transform=ax[2].transAxes, ha='left', va='center', fontsize=9, bbox=BOX)
    save(fig, '3_battery')


def fig_allan():
    A, Bd = '/home/electron/data/DAC_11082026/allan/', '/home/electron/data/DAC_11072026/allan/'

    def trace(f, key='fs'):
        S = np.load(f)
        lsb = float(S['lsb']) if 'lsb' in S.files else float(S['fs_vdd']) / 2**16
        return S[f'{key}_t'], S[f'{key}_v'], lsb

    t, v, l = trace(A + 'battery_allan.npz')
    p = np.polyfit(t, v, 1)
    rows = [('cryo-DAC, battery VDD18, raw', t, v, l, 'C0', '-'),
            (f'cryo-DAC, battery VDD18, linear drift removed ({p[0]*60e6:+.1f} $\\mu$V/min)',
             t, v - np.polyval(p, t) + v.mean(), l, 'C0', '--'),
            ('cryo-DAC, Siglent VDD18 0.96 V', *trace(Bd + 'allan_vdd_0p96.npz'), 'C1', '-'),
            ('ARTIQ Zotino ch0 (RT, 957.6 mV)', *trace(Bd + 'zotino_allan_0p958.npz'), 'C2', '-')]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
    for name, tt, vv, l, c, ls in rows:
        tau, ad = oadev(vv, float(np.median(np.diff(tt))))
        plot_ax(ax[0], tau, ad * 1e6, 'o' + ls, color=c, ms=4, lw=1.3, label=name)
        plot_ax(ax[1], tau, ad / l, 'o' + ls, color=c, ms=4, lw=1.3, label=f'{name.split(" (")[0]}: 1 LSB = {l*1e6:.1f} $\\mu$V')
    tz, vz, _ = trace(A + 'battery_allan.npz', 'zero')
    tau, ad = oadev(vz, float(np.median(np.diff(tz))))
    plot_ax(ax[0], tau, ad * 1e6, 'x:', color='k', ms=5, lw=1, label='code 0 (Keithley 2100 floor, 10 V range)')
    for a, yl, tl in ((ax[0], 'Allan deviation ($\\mu$V)', 'Allan deviation at full scale'),
                      (ax[1], 'Allan deviation (LSB)', "in units of each DAC's LSB")):
        a.set_xscale('log'); a.set_yscale('log')
        plot_ax(a, [], [], xlabel='averaging time $\\tau$ (s)', ylabel=yl, title=tl)
        a.set_ylim(top=a.get_ylim()[1] * 15)          # room for the legend above the curves
        a.legend(fontsize=8.5, loc='upper left')
    fig.text(0.5, 0.005, 'fixed for all: 300 s back-to-back reads at full scale, NPLC 1, no digital filter, >10 G$\\Omega$; '
             'overlapping ADEV, octave $\\tau$. Cryo-DAC at 4 K (VDD09 0.9 V), Zotino at RT (Keithley 2701).',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT + '4_allan.png', dpi=150); fig.savefig(OUT + '4_allan.pdf')
    print('saved', OUT + '4_allan.png')


def main():
    big_plt_font()
    os.makedirs(OUT, exist_ok=True)
    B = battery()
    fig_transfer()
    fig_inl_dnl(B)
    fig_battery(B)
    fig_allan()


if __name__ == '__main__':
    main()
