"""11/08: transfer function of the battery-powered cryo-DAC run (coarse sweep), sigma_noise = median per-code read std.
    python battery_transfer_plot.py -> battery_vdd/figures/battery_transfer.png/pdf
"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax

F = '/home/electron/data/DAC_11082026/battery_vdd'
big_plt_font()
S = np.load(F + '/data/ch0_sweep16.npz')
c, r = S['coarse_codes'], S['coarse']
v = r.mean(1); fs = S['vdd'].mean(); lsb = fs / 2**16
sd = np.median(r.std(1, ddof=1)); navg = r.shape[1] * int(S['navg'])
fig, ax = plt.subplots(1, 1, figsize=(10, 7.5))
plot_ax(ax, c, v, 'o-', color='C0', ms=4, lw=1.2,
        label=f'Full scale = {fs:.4f} V, Resolution = {lsb*1e6:.1f} $\\mu$V ({navg}x average), '
              f'$\\sigma_{{noise}}$ = {sd*1e6:.1f} $\\mu$V$_{{rms}}$ ({sd/lsb:.2f} $\\times$ resolution)')
plot_ax(ax, c, c * lsb, '--', color='k', lw=1.0, label='ideal: code / $2^{16}$ $\\times$ full scale',
        xlabel='Input Digital Code', ylabel='Measured Ch0 Output (V)', title='Cryo DAC Ch0 Measurement at 4K')
ax.set_xlim(0, 2**16); ax.legend(fontsize=10, loc='upper left')
fig.tight_layout()
fig.savefig(F + '/figures/battery_transfer.png', dpi=150); fig.savefig(F + '/figures/battery_transfer.pdf')
print('saved', F + '/figures/battery_transfer.png')
