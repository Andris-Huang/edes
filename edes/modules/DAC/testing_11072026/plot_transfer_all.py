"""All measured ch0 transfer functions (coarse sweeps, mean of the reads per code, glitch reads excluded).
    python plot_transfer_all.py

Top: cryo DAC - 4 K (11/07-08, every VDD18 point measured so far, solid) and RT (10/29 bench, 11/06 chamber, dashed).
Bottom: ARTIQ Zotino ch0 (RT, +-10 V). Each curve labelled "Full scale = <FS> V, LSB = <FS/2^16> uV"
(cryo DAC: FS = VDD18 as read back during the run; Zotino: FS = 20 V range).
-> /home/electron/data/DAC_11072026/figures/transfer_all.png/pdf
"""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_10292026'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from ch0_clean import coarse_mask, masked_stats

FIG = '/home/electron/data/DAC_11072026/figures/'


def curve(folder):
    S = np.load(folder + '/data/ch0_sweep16.npz')
    C = np.load(folder + '/data/ch0_carries.npz') if os.path.exists(folder + '/data/ch0_carries.npz') else None
    fs = float((C if C is not None else S)['vdd'].mean())
    codes, raw = S['coarse_codes'], S['coarse']
    good = coarse_mask(codes, raw, fs / 2**16)
    v = masked_stats(raw, good)[0]
    ok = good.any(1)
    return fs, codes[ok], v[ok]


def main():
    big_plt_font()
    cold = sorted(f for f in glob.glob('/home/electron/data/DAC_11072026/inl_vdd/vdd_*') if os.path.exists(f + '/data/ch0_carries.npz'))
    rt = ['/home/electron/data/DAC_11062026/quick_vdd_1p00'] + sorted(glob.glob('/home/electron/data/DAC_10292026/vdd_1p*'))
    fig, ax = plt.subplots(2, 1, figsize=(11, 14), gridspec_kw={'height_ratios': [2.2, 1]})
    cmap = plt.get_cmap('viridis')
    for i, f in enumerate(cold):
        fs, c, v = curve(f)
        plot_ax(ax[0], c, v, '-', color=cmap(i / max(len(cold) - 1, 1)), lw=1.2,
                label=f'4 K: Full scale = {fs:.2f} V, LSB = {fs/2**16*1e6:.1f} $\\mu$V')
    for k, f in enumerate(rt):
        fs, c, v = curve(f)
        plot_ax(ax[0], c, v, '--', color=f'C{k+1}', lw=1.2,
                label=f'RT {"11/06" if "1106" in f else "10/29"}: Full scale = {fs:.2f} V, LSB = {fs/2**16*1e6:.1f} $\\mu$V')
    plot_ax(ax[0], [], [], xlabel='code', ylabel='ch0 output (V)', title='cryo-DAC ch0 transfer functions (coarse, every 1024 codes)')
    ax[0].legend(fontsize=8, ncol=2, loc='upper left')
    ax[0].set_xlim(0, 2**16)
    zf = '/home/electron/data/DAC_11072026/zotino'
    if os.path.exists(zf + '/data/ch0_sweep16.npz'):
        S = np.load(zf + '/data/ch0_sweep16.npz')
        plot_ax(ax[1], S['coarse_codes'], S['coarse'].mean(1), '-', color='C0', lw=1.2,
                label=f'Zotino ch0 (RT): Full scale = 20.00 V ($\\pm$10 V), LSB = {20/2**16*1e6:.1f} $\\mu$V',
                xlabel='code', ylabel='ch0 output (V)', title='ARTIQ Zotino ch0 transfer function')
        ax[1].legend(fontsize=9, loc='upper left')
        ax[1].set_xlim(0, 2**16)
    ax[1].text(0.99, 0.03, 'fixed: 6 reads/code, NPLC 10, >10 G$\\Omega$; cryo DAC VDD09 0.9 V, scan_clk 1 kHz;\n'
               '4 K and RT 10/29 on Keithley 2100, RT 11/06 and Zotino on Keithley 2701', transform=ax[1].transAxes,
               ha='right', va='bottom', fontsize=9, bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(FIG + 'transfer_all.png', dpi=150); fig.savefig(FIG + 'transfer_all.pdf')
    print(f'{len(cold)} 4 K + {len(rt)} RT curves -> {FIG}transfer_all.png')



def main_4k():
    """4 K only (Andris 11/08): every VDD18 curve, its ideal line (code / 2^16 * VDD18, dashed, same colour),
    legend = full scale, LSB, number of reads averaged per code, median read sigma."""
    big_plt_font()
    cold = sorted(f for f in glob.glob('/home/electron/data/DAC_11072026/inl_vdd/vdd_*') if os.path.exists(f + '/data/ch0_carries.npz'))
    fig, ax = plt.subplots(1, 1, figsize=(11, 9))
    cmap = plt.get_cmap('viridis')
    for i, f in enumerate(cold):
        S = np.load(f + '/data/ch0_sweep16.npz')
        fs = float(np.load(f + '/data/ch0_carries.npz')['vdd'].mean())
        lsb = fs / 2**16
        codes, raw = S['coarse_codes'], S['coarse']
        good = coarse_mask(codes, raw, lsb)
        v, sd = masked_stats(raw, good)
        ok = good.any(1)
        col = cmap(i / max(len(cold) - 1, 1))
        sig = np.nanmedian(sd[ok])
        plot_ax(ax, codes[ok], v[ok], '-', color=col, lw=1.2,
                label=f'Full scale = {fs:.2f} V, LSB = {lsb*1e6:.1f} $\\mu$V, N = {raw.shape[1]} avg, '
                      f'$\\sigma$ = {sig*1e6:.0f} $\\mu$V ({sig/lsb:.1f} LSB)')
        plot_ax(ax, codes, codes * lsb, '--', color=col, lw=1.0)
    plot_ax(ax, [], [], '--', color='k', lw=1.0, label='dashed: ideal, code / $2^{16}$ $\\times$ full scale',
            xlabel='code', ylabel='ch0 output (V)', title=f'cryo-DAC ch0 at 4 K: transfer functions, {len(cold)} VDD18 values')
    ax.legend(fontsize=7.5, loc='upper left')
    ax.set_xlim(0, 2**16)
    ax.text(0.99, 0.03, 'swept: code (every 1024) and VDD18 (= full scale); fixed: VDD09 0.9 V, T = 4 K, scan_clk 1 kHz,\n'
            'Keithley 2100 NPLC 10, >10 G$\\Omega$; $\\sigma$ = median over codes of the std of the N reads',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5,
            bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(FIG + 'transfer_4K.png', dpi=150); fig.savefig(FIG + 'transfer_4K.pdf')
    print(f'{len(cold)} 4 K curves -> {FIG}transfer_4K.png')


if __name__ == '__main__':
    main_4k() if '--4k' in sys.argv else main()
