"""Calibrate a raw Zotino channel (default ch 30, 0-indexed = HEMT gate) on the Keithley 2100 (DCV), 12/04/2026.

    python zotino_cal.py [--channel 30] [--vmin -2.0] [--vmax 0.0] [--step 0.1]

Fit V_out = gain * V_set + offset; stored in zotino_ch<N>_cal.json next to this file (used by hemt_iv.Gate).
Data + plot to /home/electron/data/HEMT_IV_RT_<MMDDYYYY>/zotino_cal/.
"""
import argparse, json, os, time
from datetime import datetime
import numpy as np
import pyvisa as visa
from hemt_iv import Gate, K2100_ADDR, fnum, OUT_DEFAULT

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--channel', type=int, default=30)
    ap.add_argument('--vmin', type=float, default=-2.0)
    ap.add_argument('--vmax', type=float, default=0.0)
    ap.add_argument('--step', type=float, default=0.1)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--out', default=f'{OUT_DEFAULT}/zotino_cal')
    a = ap.parse_args()
    ki = visa.ResourceManager().open_resource(K2100_ADDR); ki.timeout = 20000
    ki.write('*CLS'); ki.write('CONF:VOLT:DC 10'); ki.write('VOLT:DC:NPLC 10'); ki.write('SAMP:COUN 1')
    g = Gate(a.channel, cal=False)
    vs = np.round(np.arange(a.vmin, a.vmax + 1e-9, a.step), 4) + 0.0
    rows = []
    for v in vs:
        g.set(v); time.sleep(0.5)
        x = [fnum(ki.query('READ?')) for _ in range(a.n)]
        rows.append((v, np.mean(x), np.std(x)))
        print(f'  set {v:+.3f} V -> {np.mean(x)*1e3:+10.4f} mV (std {np.std(x)*1e6:.1f} uV)', flush=True)
    g.set(0.0)
    r = np.array(rows); gain, offset = np.polyfit(r[:, 0], r[:, 1], 1)
    res = r[:, 1] - (gain * r[:, 0] + offset)
    print(f'gain {gain:.6f}, offset {offset*1e3:+.3f} mV, residual rms {np.std(res)*1e6:.1f} uV, max {np.abs(res).max()*1e6:.1f} uV')
    stamp = datetime.now().strftime('%m%d_%H%M%S')
    cal = os.path.join(HERE, f'zotino_ch{a.channel}_cal.json')
    json.dump(dict(gain=gain, offset=offset, residual_rms=float(np.std(res)), date=stamp, channel=a.channel,
                   range_V=[a.vmin, a.vmax], meter='Keithley 2100 DCV NPLC 10'), open(cal, 'w'), indent=1)
    os.makedirs(a.out, exist_ok=True)
    np.savez(f'{a.out}/zotino_ch{a.channel}_cal_{stamp}.npz', v_set=r[:, 0], v_out=r[:, 1], v_std=r[:, 2], gain=gain, offset=offset)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax, title_case_figure
    big_plt_font()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_ax(ax[0], r[:, 0], r[:, 1], 'o', c='C0', label='Data')
    plot_ax(ax[0], r[:, 0], gain * r[:, 0] + offset, '-', c='C1', label='Fit')
    ax[0].set_xlabel('Setpoint (V)'); ax[0].set_ylabel('Output (V)'); ax[0].set_title('(a) Output vs Setpoint')
    ax[0].legend(fontsize='small')
    plot_ax(ax[1], r[:, 0], res * 1e6, '.-', c='C0')
    ax[1].set_xlabel('Setpoint (V)'); ax[1].set_ylabel('Residual ($\\mu$V)'); ax[1].set_title('(b) Fit Residual')
    title_case_figure(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.01, 0.01, f'$\\bf{{Zotino\\ ch\\ {a.channel}:\\ gain\\ {gain:.5f},\\ offset\\ {offset*1e3:+.2f}\\ mV.}}$ (0-indexed channel) '
             f'Setpoint swept {a.vmin} to {a.vmax} V, output read on the Keithley 2100 (mean of {a.n}); '
             f'residual rms {np.std(res)*1e6:.0f} uV.', fontsize='small', va='bottom')
    png = f'{a.out}/zotino_ch{a.channel}_cal_{stamp}.png'
    fig.savefig(png, dpi=150, bbox_inches='tight'); print('saved', cal, png)


if __name__ == '__main__':
    main()
