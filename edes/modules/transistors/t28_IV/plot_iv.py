"""Plots for an iv_meas.py sweep:
    python plot_iv.py <sweep.npz> [--rd OHM] [--rs OHM] [--vs0 V] [--show]

All axes use the MEASURED terminal voltages (Agilent = drain, Keithley 2701 = gate), corrected for series
resistance that the meters cannot see (re-doable here with --rd/--rs, default = what the run used):
  nMOS: V_S = |I| R_s (ground return)           V_GS = V_g - V_S,  V_DS = V_d - |I| R_d - V_S
  pMOS: V_S = V_S0 - |I| R_s (source on VDD09)  V_SG = V_S - V_g,  V_SD = V_S - V_d - |I| R_d
        V_S0 = VDD09 at the chip with no current (zero-crossing measurement in iv_meas, or --vs0); V_S itself
        is not measurable, so R_s is an assumption (cables 5-17 ohm) and is printed on the figure.
Output curves: I_D vs measured V_DS at every point (legend = measured V_GS of that curve).
Transfer curves: the measured V_DS of each point scatters by up to the servo tolerance, so every V_GS curve's
I_D(V_DS) and V_GS(V_DS) are linearly interpolated to the nominal V_DS before plotting I_D vs measured V_GS.
Figure 2: spread of the N_avg repeated I_D readings vs mean.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument('npz'); ap.add_argument('--rd', type=float); ap.add_argument('--rs', type=float)
ap.add_argument('--vs0', type=float); ap.add_argument('--show', action='store_true')
args = ap.parse_args()
if args.show:
    os.environ.setdefault('DISPLAY', ':1'); matplotlib.use('TkAgg')
else:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax

big_plt_font()
d = np.load(args.npz, allow_pickle=True)
out = os.path.dirname(os.path.abspath(args.npz)); figdir = f'{out}/figures'; os.makedirs(figdir, exist_ok=True)
name = os.path.basename(args.npz)[:-4]
meta = json.loads(str(d['meta']))
pol = meta['polarity']
rd = float(d['Rd']) if args.rd is None else args.rd
rs = float(d['Rs']) if args.rs is None else args.rs
I = d['I'] * 1e3                                   # mA, (nVGS, nVDS, N_avg)
Im, Is = I.mean(-1), I.std(-1)
Ia = np.abs(Im) * 1e-3                             # A, for the IR corrections
Vd, Vg = d['Vd_meas'], d['Vg_meas']
if pol == 'nmos':
    VS = Ia * rs
    VGS, VDS = Vg - VS, Vd - Ia * rd - VS
    gl, dl = '$V_{GS}$', '$V_{DS}$'
else:
    vs0 = float(d['VS0']) if args.vs0 is None else args.vs0
    VS = vs0 - Ia * rs
    VGS, VDS = VS - Vg, VS - Vd - Ia * rd
    gl, dl = '$V_{SG}$', '$V_{SD}$'
dev = f"{meta['device']} {meta['W']}/{meta['L']} {pol} {meta['flavor']}, RT"
corr = f"R_d = {rd:g} Ω, R_s = {rs:g} Ω" + (f", V_S0 = {vs0:.3f} V" if pol == 'pmos' else '')
nG, nD = Im.shape
VDS_nom = d['VDS']


def interp(x, y, x0, ext=0.015):
    """linear interpolation of y(x) at x0; linear extrapolation up to `ext` V beyond the measured range"""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return np.nan
    o = np.argsort(x); x, y = x[o], y[o]
    if x0 < x[0] - ext or x0 > x[-1] + ext:
        return np.nan
    if x0 < x[0]:
        return y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (x0 - x[0])
    if x0 > x[-1]:
        return y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (x0 - x[-1])
    return np.interp(x0, x, y)


I_t = np.array([[interp(VDS[a], Im[a], v) for v in VDS_nom] for a in range(nG)])
VGS_t = np.array([[interp(VDS[a], VGS[a], v) for v in VDS_nom] for a in range(nG)])
dVDS = np.nanmax(np.abs(VDS - VDS_nom[None, :]))

# ---- 1. IV curves
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
sel = np.arange(nG)[::max(1, int(np.ceil(nG / 10)))]
for a in sel[::-1]:
    plot_ax(ax[0], VDS[a], np.abs(Im[a]), 'o-', ms=3, lw=1.5, label=f'{np.nanmean(VGS[a]):.2f}',
            xlabel=f'{dl} measured (V)', ylabel='$|I_D|$ (mA)', title=f'$I_D$ vs {dl} (swept), {gl} fixed')
ax[0].legend(title=f'{gl} (V)', fontsize=10, ncol=2)
csel = np.arange(nD)[::max(1, int(np.ceil(nD / 10)))]
for c in csel:
    plot_ax(ax[1], VGS_t[:, c], np.abs(I_t[:, c]), 'o-', ms=3, lw=1.5, label=f'{VDS_nom[c]:.2f}',
            xlabel=f'{gl} measured (V)', ylabel='$|I_D|$ (mA)', title=f'$I_D$ vs {gl} (swept), {dl} fixed')
ax[1].set_yscale('log'); ax[1].legend(title=f'{dl} (V), interp.', fontsize=10, ncol=2)
fig.suptitle(f'{dev}; mean of {I.shape[-1]} readings; {corr}; transfer curves interpolated to nominal {dl} '
             f'(max |meas - nominal| {dVDS*1e3:.0f} mV)', fontsize=12)
fig.tight_layout()
fig.savefig(f'{figdir}/{name}_IV.png', dpi=150)

# ---- 2. variation over the N_avg readings
fig2, ax2 = plt.subplots(1, 2, figsize=(15, 6))
for c in csel:
    m = np.abs(Im[:, c])
    plot_ax(ax2[0], m, Is[:, c] * 1e3, 'o', ms=4, label=f'{VDS_nom[c]:.2f}',
            xlabel='mean $|I_D|$ (mA)', ylabel='std of $I_D$ ($\\mu$A)', title='absolute spread')
    plot_ax(ax2[1], m, Is[:, c] / m * 1e6, 'o', ms=4, label=f'{VDS_nom[c]:.2f}',
            xlabel='mean $|I_D|$ (mA)', ylabel='std / mean (ppm)', title='relative spread')
for x in ax2:
    x.set_xscale('log'); x.set_yscale('log')
ax2[0].legend(title=f'{dl} (V)', fontsize=10, ncol=2)
fig2.suptitle(f'{dev}: spread of {I.shape[-1]} repeated $I_D$ readings per bias point '
              f'(swept: {gl}, {dl}; Keithley 2100 NPLC 1)', fontsize=13)
fig2.tight_layout()
fig2.savefig(f'{figdir}/{name}_variation.png', dpi=150)

# ---- 3. peak-to-peak spread (max - min) / mean over the N_avg readings
rng = (np.nanmax(I, -1) - np.nanmin(I, -1)) / np.abs(Im)
fig4, ax4 = plt.subplots(figsize=(9, 6))
for c in csel:
    plot_ax(ax4, np.abs(Im[:, c]), rng[:, c] * 100, 'o', ms=4, label=f'{VDS_nom[c]:.2f}',
            xlabel='mean $|I_D|$ (mA)', ylabel='(max - min) / mean (%)',
            title=f'{dev}\npeak-to-peak spread of {I.shape[-1]} readings (swept: {gl}, {dl})')
ax4.set_xscale('log'); ax4.set_yscale('log')
ax4.legend(title=f'{dl} (V)', fontsize=10, ncol=2)
ax4.title.set_fontsize(13)
fig4.tight_layout()
fig4.savefig(f'{figdir}/{name}_range.png', dpi=150)

# ---- delay test
dt = f'{out}/delay_test.json'
if os.path.exists(dt):
    D = json.load(open(dt))
    fig3, ax3 = plt.subplots(figsize=(9, 6))
    for k, v in D['tests'].items():
        t, i = np.array(v['t']), np.array(v['I'])
        plot_ax(ax3, t * 1e3, (i - v['final']) / max(abs(v['final']), 1e-9) * 100, '-', lw=1,
                label=f"{k} ({v['t_settle']*1e3:.0f} ms)", xlabel='time after set command (ms)',
                ylabel='$(I_D - I_{final})/I_{final}$ (%)', title=f"step response, recommended delay "
                f"{D['recommended']*1e3:.0f} ms")
    ax3.set_ylim(-5, 5); ax3.legend(fontsize=9)
    fig3.tight_layout(); fig3.savefig(f'{figdir}/delay_test.png', dpi=150)

print(f'figures in {figdir} ({corr}; max |VDS meas - nominal| {dVDS*1e3:.1f} mV)')
if args.show:
    plt.show()
