"""11/08: drift-corrected INL / DNL of the battery-powered cryo-DAC run (battery_inl.py output).
    python battery_analysis.py [folder]

INL: during the coarse sweep 0xFFFE was re-read after every 4th code (checkpoints). VDD18(code index) is interpolated
between checkpoints and every coarse value is rescaled to the mean VDD18: v_corr = v * <VDD18> / VDD18(i). INL is then
the residual from the best-fit line, in LSB = fitted slope. Raw (uncorrected) INL shown for comparison.
DNL: chopped carry steps (n-1, n, n+1, n+2 cycled), DNL per cycle from the same cycle (drift over ~4 s cancels to
< 0.05 LSB), mean +- s.e.; cycles with a bad neighbour bit-0 step (load error < reload tolerance) dropped.
Compared with the Siglent sweep (6 reads/code, no chopping) at the nearest VDD18 (1.60 V).
-> <folder>/figures/battery_inl_dnl_corrected.png/pdf
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from filtered_inl import analyse_new
from compare_dacs import load

F = sys.argv[1] if len(sys.argv) > 1 else '/home/electron/data/DAC_11082026/battery_vdd'


def main():
    big_plt_font()
    S = np.load(F + '/data/ch0_sweep16.npz')
    codes, v = S['coarse_codes'], S['coarse'].mean(1)
    vdd = S['vdd']
    n = len(codes)
    idx = np.r_[-0.5, np.arange(0, n, 4), n]            # start, every 4th code (incl. 0), 'coarse done'
    assert len(idx) == len(vdd), (len(idx), len(vdd))
    vdd_i = np.interp(np.arange(n), idx, vdd)
    vc = v * vdd.mean() / vdd_i
    out = {}
    for k, y in (('raw', v), ('corr', vc)):
        p = np.polyfit(codes, y, 1)
        out[k] = (y - np.polyval(p, codes)) / p[0]
    # how well do the checkpoints track the drift: residual of each checkpoint vs interpolation of its neighbours
    mid = (vdd[1:-1] - 0.5 * (vdd[:-2] + vdd[2:]))
    N = analyse_new(F)
    lsb = N['lsb']
    # even-code-only carry DNL: V(n+1) - V(n-1) - 2 LSB (n-1, n+1 even for j >= 1; odd codes change the scan_out
    # state and, with the battery's source resistance, VDD18); per cycle, outlier cycles (> 5 LSB off the median) out
    C = np.load(F + '/data/ch0_carries.npz'); R = C['reads']
    dnl_e, err_e = np.full(16, np.nan), np.full(16, np.nan)
    for g in range(1, 16):
        x = (R[g, 2] - R[g, 0]) / lsb - 2
        x = x[np.abs(x - np.median(x)) < 5]
        dnl_e[g] = x.mean(); err_e[g] = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    N['dnl'], N['err'] = dnl_e, err_e
    print(f'VDD18 {vdd.mean()*1e3:.3f} mV, span during coarse {np.ptp(vdd)*1e6:.1f} uV ({np.ptp(vdd)/lsb:.1f} LSB); '
          f'checkpoint-to-interpolation residual rms {mid.std()*1e6:.2f} uV ({mid.std()/lsb:.2f} LSB)')
    for k in out:
        print(f'INL {k}: {out[k].min():+.2f} .. {out[k].max():+.2f} LSB')
    O = load('/home/electron/data/DAC_11072026/inl_vdd/vdd_1p60')
    for j in range(16):
        print(f'  bit {j:2d}: DNL {N["dnl"][j]:+7.3f} +- {N["err"][j]:.3f}   Siglent 1.60 V {O["dnl_j"][j]:+7.2f}')

    fig, ax = plt.subplots(2, 1, figsize=(10, 11))
    plot_ax(ax[0], O['codes'], O['inl'], 's-', color='C2', lw=0.8, ms=3, label='Siglent VDD18 1.60 V (11/08 sweep)')
    plot_ax(ax[0], codes, out['raw'], 'o-', color='C1', lw=0.8, ms=3, label='battery, raw')
    plot_ax(ax[0], codes, out['corr'], 'o-', color='C0', lw=1.4, ms=4,
            label=f'battery, drift-corrected (VDD18 moved {np.ptp(vdd)/lsb:.0f} LSB during the sweep)',
            xlabel='code', ylabel='INL (LSB)',
            title=f'cryo-DAC ch0, 4 K, VDD18 = {vdd.mean():.4f} V (battery): drift-corrected INL / DNL')
    ax[0].axhline(0, color='k', lw=0.8); ax[0].set_xlim(0, 2**16); ax[0].legend(fontsize=10)
    jj = np.arange(16)
    plot_ax(ax[1], jj + 0.15, O['dnl_j'], 's', color='C2', ms=6, label='Siglent 1.60 V: 6 reads/code')
    ax[1].errorbar(jj - 0.15, N['dnl'], yerr=N['err'], fmt='o', color='C0', ms=6, capsize=3,
                   label=f'battery: even codes only, V(n+1) - V(n-1) - 2, {N["cycles"]} chop cycles (s.e.)')
    ax[1].axhline(0, color='k', lw=0.8); ax[1].set_xticks(jj)
    plot_ax(ax[1], [], [], xlabel='carry bit j (step to code m$\\cdot 2^{j+1} + 2^j$)', ylabel='carry DNL (LSB)')
    ax[1].legend(fontsize=10, loc='upper left')
    nf = S['noise_fs']
    ax[1].text(0.99, 0.03, f'fixed: VDD18 = settled alkaline cell ({vdd.mean():.4f} V), VDD09 0.9 V, T = 4 K, scan_clk 1 kHz;\n'
               f'Keithley 2100 10 V range, NPLC 10; full-scale read noise {nf.std()*1e6:.2f} uV '
               f'({nf.std()/lsb:.3f} LSB); 1 LSB = {lsb*1e6:.1f} $\\mu$V',
               transform=ax[1].transAxes, ha='right', va='bottom', fontsize=9,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(F + '/figures/battery_inl_dnl_corrected.png', dpi=150)
    fig.savefig(F + '/figures/battery_inl_dnl_corrected.pdf')
    print('saved', F + '/figures/battery_inl_dnl_corrected.png')


if __name__ == '__main__':
    main()
