"""11/07-08 cryo-DAC ch0 comparison: 4 K vs RT across VDD18, and cryo DAC vs ARTIQ Zotino ch0 (all in LSB).
    python compare_dacs.py

Inputs (all ch0_sweep16.npz + ch0_carries.npz, same measurement set, analysed like ch0_summary_plot.py):
  4 K   /home/electron/data/DAC_11072026/inl_vdd/vdd_*            (VDD18 0.8 - 1.8 V, Siglent, Keithley 2100)
  RT    /home/electron/data/DAC_11062026/quick_vdd_1p00            (cryo chamber warm, 1.0 V, 2701)
        /home/electron/data/DAC_10292026/vdd_1p20, 1p50, 1p80      (bench, Rigol; VDD read ~90 mV off then -> LSB ~5 % off)
  Zotino /home/electron/data/DAC_11072026/zotino                   (RT, 16 bit over +-10 V, FSR = 20 V)
Per dataset: LSB = FS / 2^16; INL = coarse sweep (every 1024 codes, glitch reads excluded) vs its best-fit line;
DNL per carry bit j from the carry measurement; read noise sigma = std of the 6 reads at each coarse code.
Figures -> /home/electron/data/DAC_11072026/figures/{dac_vs_vdd_4K_RT, cryo_vs_zotino}.png/pdf; table printed.
"""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_10292026'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from ch0_clean import coarse_mask, read_mask, masked_stats

FIG = '/home/electron/data/DAC_11072026/figures/'


def load(folder):
    S = np.load(folder + '/data/ch0_sweep16.npz')
    C = np.load(folder + '/data/ch0_carries.npz')
    fs = float(C['vdd'].mean())
    lsb = fs / 2**16
    codes, raw = S['coarse_codes'], S['coarse']
    good = coarse_mask(codes, raw, lsb)
    v, sd = masked_stats(raw, good)
    ok = good.any(1)
    fit = np.polyfit(codes[ok], v[ok], 1)
    inl = (v - np.polyval(fit, codes)) / lsb
    m = masked_stats(C['reads'], read_mask(C['reads'], lsb))[0]     # (groups, 4): V(n-1), V(n), V(n+1), V(n+2)
    step = (m[:, 2] - m[:, 1]) / lsb - 1
    # undetected load error (one extra low bit, < the 1.5 mV reload threshold): for j >= 1 the neighbour steps
    # n-1 -> n and n+1 -> n+2 are bit-0 steps (~1 LSB); if one is > 10 LSB off, rebuild the carry step from the
    # other three codes and the median bit-0 step
    b0 = np.r_[(m[1:, 1] - m[1:, 0]), (m[1:, 3] - m[1:, 2])] / lsb
    s0 = np.median(b0)
    for g, j in enumerate(C['j']):
        if j == 0:
            continue
        lo_bad, hi_bad = abs((m[g, 1] - m[g, 0]) / lsb - s0) > 10, abs((m[g, 3] - m[g, 2]) / lsb - s0) > 10
        if lo_bad and not hi_bad:
            new = (m[g, 2] - m[g, 0]) / lsb - s0 - 1
        elif hi_bad and not lo_bad:
            new = (m[g, 3] - m[g, 1]) / lsb - s0 - 1
        else:
            continue
        if abs(new) > 15:                        # rebuilt value implausible too: keep the original, flag it
            print(f'  {os.path.basename(folder)}: bit {j} (n=0x{int(C["n"][g]):04X}) neighbour step off, '
                  f'rebuild implausible ({new:+.0f} LSB) - kept {step[g]:+.1f} LSB')
            continue
        print(f'  {os.path.basename(folder)}: bit {j} (n=0x{int(C["n"][g]):04X}) load error at '
              f'{"n" if lo_bad else "n+1"}, DNL {step[g]:+.1f} -> {new:+.1f} LSB')
        step[g] = new
    dnl_j = np.array([step[C['j'] == j].mean() for j in range(16)])
    noise = {int(c): np.nanstd(r) / lsb for c, r in zip(S['noise_codes'], S['noise'])}
    return dict(fs=fs, lsb=lsb, codes=codes[ok], inl=inl[ok], sd=sd[ok] / lsb, dnl_j=dnl_j,
                gain=100 * (fit[0] / lsb - 1), noise=noise, n_bad=int((~good).sum()))


def main():
    big_plt_font()
    os.makedirs(FIG, exist_ok=True)
    cold = {float(f.split('vdd_')[1].replace('p', '.')): load(f)
            for f in sorted(glob.glob('/home/electron/data/DAC_11072026/inl_vdd/vdd_*'))}
    rt = {1.0: load('/home/electron/data/DAC_11062026/quick_vdd_1p00')}
    for f in sorted(glob.glob('/home/electron/data/DAC_10292026/vdd_1p*')):
        rt[float(f.split('vdd_')[1].replace('p', '.'))] = load(f)
    zf = '/home/electron/data/DAC_11072026/zotino'
    zot = load(zf) if os.path.exists(zf + '/data/ch0_carries.npz') else None

    def row(name, d):
        return (f'{name:22s} INL {d["inl"].min():+6.1f} .. {d["inl"].max():+6.1f} LSB | carry DNL bits 0-12 '
                f'{d["dnl_j"][:13].min():+5.2f} .. {d["dnl_j"][:13].max():+5.2f}, bit13 {d["dnl_j"][13]:+6.1f}, '
                f'bit14 {d["dnl_j"][14]:+6.1f}, bit15 {d["dnl_j"][15]:+6.1f} LSB | read sigma median {np.median(d["sd"]):.2f} LSB '
                f'(mid {d["noise"].get(0x8000, np.nan):.2f}, FS {d["noise"].get(0xFFFF, np.nan):.2f}) | gain {d["gain"]:+.2f} %')
    for v, d in cold.items():
        print(row(f'4K  VDD18 {v:.1f} V', d))
    for v, d in sorted(rt.items()):
        print(row(f'RT  VDD18 {v:.1f} V', d))
    if zot:
        print(row('Zotino (RT, 20 V FSR)', zot))

    # --- figure 1: cryo DAC vs VDD18, 4 K vs RT
    fig, ax = plt.subplots(3, 1, figsize=(10, 14), sharex=True)
    for k, (dd, lab, c, mk) in enumerate(((cold, '4 K', 'C0', 'o-'), (rt, 'RT', 'C1', 's--'))):
        vv = np.array(sorted(dd))
        lo = np.array([dd[v]['inl'].min() for v in vv]); hi = np.array([dd[v]['inl'].max() for v in vv])
        ax[0].fill_between(vv, lo, hi, color=c, alpha=0.25, lw=0)
        plot_ax(ax[0], vv, hi, mk, color=c, lw=1.2, label=f'{lab}: max / min of INL (shaded between)')
        plot_ax(ax[0], vv, lo, mk, color=c, lw=1.2)
        for j, mj in zip((13, 14, 15), ('v', '^', 'o')):
            plot_ax(ax[1], vv, [dd[v]['dnl_j'][j] for v in vv], mk[0:1].replace('o', mj).replace('s', mj) + mk[1:],
                    color=c, lw=1.2, mfc='white' if k else c, label=f'{lab}: bit {j} carry')
        plot_ax(ax[2], vv, [np.median(dd[v]['sd']) for v in vv], mk, color=c, lw=1.2, label=f'{lab}: median over codes')
        plot_ax(ax[2], vv, [dd[v]['noise'].get(0xFFFF, np.nan) for v in vv], mk, color=c, lw=1.2, mfc='white',
                label=f'{lab}: at 0xFFFF (20 reads)')
    ax[0].axhline(0, color='k', lw=1)
    ax[1].axhline(0, color='k', lw=1)
    plot_ax(ax[0], [], [], ylabel='INL vs best-fit line (LSB)', title='cryo-DAC ch0 vs VDD18: 4 K (11/07) vs RT (10/29, 11/06)')
    plot_ax(ax[1], [], [], ylabel='major-carry DNL (LSB)')
    plot_ax(ax[2], [], [], xlabel='VDD18 (V)', ylabel='read noise $\\sigma$ (LSB)')
    for a in ax:
        a.legend(fontsize=9, ncol=2)
    ax[0].text(0.99, 0.55, 'swept: VDD18; fixed: VDD09 0.9 V, scan_clk 1 kHz, 6 reads/code NPLC 10\n'
               '1 LSB = VDD18 / $2^{16}$; RT 10/29 bench VDD read ~90 mV off (LSB ~5 % off)',
               transform=ax[0].transAxes, ha='right', va='center', fontsize=9,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(FIG + 'dac_vs_vdd_4K_RT.png', dpi=150); fig.savefig(FIG + 'dac_vs_vdd_4K_RT.pdf')
    print('saved', FIG + 'dac_vs_vdd_4K_RT.png')

    # --- figure 2: cryo DAC (4 K, VDD18 1.8 V) vs Zotino, full code range, in LSB
    if zot:
        cd = cold[max(cold)]
        fig, ax = plt.subplots(3, 1, figsize=(10, 14))
        for d, lab, c, mk in ((cd, f'cryo DAC, 4 K, VDD18 {max(cold):.1f} V (1 LSB = {cd["lsb"]*1e6:.1f} $\\mu$V)', 'C0', 'o-'),
                              (zot, f'Zotino ch0, RT, $\\pm$10 V (1 LSB = {zot["lsb"]*1e6:.1f} $\\mu$V)', 'C1', 's-')):
            plot_ax(ax[0], d['codes'], d['inl'], mk, color=c, ms=3, lw=1, label=lab)
            plot_ax(ax[1], np.arange(16), d['dnl_j'], mk, color=c, ms=5, lw=1, label=lab)
            plot_ax(ax[2], d['codes'], d['sd'], mk, color=c, ms=3, lw=1, label=lab)
        ax[0].axhline(0, color='k', lw=1); ax[1].axhline(0, color='k', lw=1)
        plot_ax(ax[0], [], [], xlabel='code', ylabel='INL vs best-fit line (LSB)',
                title='cryo DAC vs ARTIQ Zotino, full code range, in LSB')
        plot_ax(ax[1], [], [], xlabel='carry bit j', ylabel='carry DNL (LSB)')
        ax[1].set_xticks(range(16))
        plot_ax(ax[2], [], [], xlabel='code', ylabel='read noise $\\sigma$ (LSB, 6 reads)')
        ax[2].set_yscale('log')
        for a in ax:
            a.legend(fontsize=9)
        ax[0].set_xlim(0, 2**16); ax[2].set_xlim(0, 2**16)
        ax[2].text(0.99, 0.45, 'swept: code (every 1024; carries at n = m$2^{j+1}$+$2^j$-1); fixed: 6 reads/code, NPLC 10, >10 G$\\Omega$\n'
                   'cryo DAC on Keithley 2100 (10 V range), Zotino on Keithley 2701 (10 V range)',
                   transform=ax[2].transAxes, ha='right', va='center', fontsize=9,
                   bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
        fig.tight_layout()
        fig.savefig(FIG + 'cryo_vs_zotino.png', dpi=150); fig.savefig(FIG + 'cryo_vs_zotino.pdf')
        print('saved', FIG + 'cryo_vs_zotino.png')


if __name__ == '__main__':
    main()
