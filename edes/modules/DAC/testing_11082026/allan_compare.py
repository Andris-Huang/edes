"""11/08: Allan deviation at full scale - cryo-DAC with battery VDD18 (raw and drift-corrected), cryo-DAC with Siglent
VDD18 (0.96 V, 11/08), ARTIQ Zotino ch0 (957.6 mV, 11/08). Same protocol for all (300 s back-to-back reads at the code,
NPLC 1, no filter, >10 GOhm). Drift correction for the battery: a straight line (battery discharge / relaxation over the
5 min) is fitted to the full-scale trace and subtracted.
    python allan_compare.py -> /home/electron/data/DAC_11082026/figures/allan_compare.png/pdf
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax
from allan_fs import oadev

A = '/home/electron/data/DAC_11082026/allan/'
B = '/home/electron/data/DAC_11072026/allan/'
OUT = '/home/electron/data/DAC_11082026/figures/'


def trace(f, key='fs'):
    S = np.load(f)
    t, v = S[f'{key}_t'], S[f'{key}_v']
    lsb = float(S['lsb']) if 'lsb' in S.files else float(S['fs_vdd']) / 2**16
    return t, v, lsb


def main():
    big_plt_font()
    rows = []
    t, v, lsb = trace(A + 'battery_allan.npz')
    p = np.polyfit(t, v, 1)
    rows.append(('cryo-DAC, battery VDD18, raw', t, v, lsb, 'C0', '-'))
    rows.append((f'cryo-DAC, battery VDD18, drift-corrected ({p[0]*60e6:+.1f} $\\mu$V/min removed)',
                 t, v - np.polyval(p, t) + v.mean(), lsb, 'C0', '--'))
    t2, v2, l2 = trace(B + 'allan_vdd_0p96.npz')
    rows.append(('cryo-DAC, Siglent VDD18 0.96 V', t2, v2, l2, 'C1', '-'))
    t3, v3, l3 = trace(B + 'zotino_allan_0p958.npz')
    rows.append(('ARTIQ Zotino ch0 (RT, 957.6 mV; Keithley 2701)', t3, v3, l3, 'C2', '-'))
    tz, vz, _ = trace(A + 'battery_allan.npz', 'zero')
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
    print(f'{"source":75s} {"sigma uV":>9s} {"sigma LSB":>9s} {"min ADEV uV":>11s} {"(LSB)":>7s}')
    for name, tt, vv, l, c, ls in rows:
        dt = float(np.median(np.diff(tt)))
        tau, ad = oadev(vv, dt)
        plot_ax(ax[0], tau, ad * 1e6, 'o' + ls, color=c, ms=4, lw=1.3, label=f'{name}: $\\sigma$ {vv.std()*1e6:.2f} $\\mu$V')
        plot_ax(ax[1], tau, ad / l, 'o' + ls, color=c, ms=4, lw=1.3,
                label=f'{name.split(" (")[0]}: 1 LSB = {l*1e6:.1f} $\\mu$V')
        print(f'{name:75s} {vv.std()*1e6:9.2f} {vv.std()/l:9.3f} {ad.min()*1e6:11.3f} {ad.min()/l:7.4f}')
    dtz = float(np.median(np.diff(tz)))
    tau, ad = oadev(vz, dtz)
    plot_ax(ax[0], tau, ad * 1e6, 'x:', color='k', ms=5, lw=1, label='code 0 (Keithley 2100 floor, 10 V range)')
    for a_, yl in ((ax[0], 'Allan deviation ($\\mu$V)'), (ax[1], 'Allan deviation (LSB)')):
        a_.set_xscale('log'); a_.set_yscale('log')
        plot_ax(a_, [], [], xlabel='averaging time $\\tau$ (s)', ylabel=yl)
    ax[0].set_title('Allan deviation at full scale'); ax[1].set_title('in units of each DAC\'s LSB')
    ax[0].legend(fontsize=8.5, loc='upper left'); ax[1].legend(fontsize=8.5, loc='upper left')
    fig.text(0.5, 0.005, 'fixed for all: 300 s of back-to-back reads at full scale, NPLC 1, no digital filter, >10 G$\\Omega$; '
             'overlapping ADEV, octave $\\tau$. Cryo-DAC at 4 K (VDD09 0.9 V), Zotino at RT.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(OUT + 'allan_compare.png', dpi=150); fig.savefig(OUT + 'allan_compare.pdf')
    print('saved', OUT + 'allan_compare.png')


if __name__ == '__main__':
    main()
