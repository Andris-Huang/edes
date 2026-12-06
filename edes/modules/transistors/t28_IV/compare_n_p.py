"""I_D vs |V_GS| for an nMOS and a pMOS fine run on one plot, pMOS corrected for the source-line resistance.
    python compare_n_p.py <nmos.npz> <pmos.npz> [--rs OHM] [--vds 0.1 0.4 0.7] [--show]

R_s (pMOS source = VDD09 cryo line, no meter on it) is not measurable directly. Expected value = the drain-line
resistance supply -> Agilent fitted from the same data (both polarities, same cryo cable type); printed on the plot.
pMOS at the chip: V_S = V_S0 - |I| R_s, V_SG = V_S - V_g, V_SD = V_S - V_d.  nMOS: V_GS = V_g, V_DS = V_d (source on
the chip ground; the 8u-vs-32u width comparison puts the resistance beyond the Agilent at only ~0-2 ohm).
Each |V_GS| curve's I_D(|V_DS|) is interpolated to the nominal |V_DS| before plotting.
"""
import argparse, json, os
import numpy as np
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument('nmos'); ap.add_argument('pmos')
ap.add_argument('--rs', type=float, default=None); ap.add_argument('--vds', type=float, nargs='+', default=[0.1, 0.4, 0.7])
ap.add_argument('--show', action='store_true')
args = ap.parse_args()
if args.show:
    os.environ.setdefault('DISPLAY', ':1'); matplotlib.use('TkAgg')
else:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax

big_plt_font()


def drain_line_R(d, pol):
    I = np.abs(d['I'].mean(-1))
    dv = (d['Vd_set'] - d['Vd_meas']) if pol == 'nmos' else (d['Vd_meas'] - d['Vd_set'])
    m = (I > 0.5e-3) & np.isfinite(dv) & (d['Vd_set'] > 0.0005)
    return np.polyfit(I[m], dv[m], 1)[0]


def interp(x, y, x0, ext=0.015):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return np.nan
    o = np.argsort(x); x, y = x[o], y[o]
    if x0 < x[0] - ext or x0 > x[-1] + ext:
        return np.nan
    return float(np.interp(x0, x, y, left=y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (x0 - x[0]),
                           right=y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (x0 - x[-1])))


dn, dp = np.load(args.nmos, allow_pickle=True), np.load(args.pmos, allow_pickle=True)
mn, mp = json.loads(str(dn['meta'])), json.loads(str(dp['meta']))
Rn, Rp = drain_line_R(dn, 'nmos'), drain_line_R(dp, 'pmos')
rs = float(np.mean([Rn, Rp])) if args.rs is None else args.rs

# nMOS: measured terminal voltages
In = np.abs(dn['I'].mean(-1)); VGSn, VDSn = dn['Vg_meas'], dn['Vd_meas']
# pMOS: source corrected by I*R_s
Ip = np.abs(dp['I'].mean(-1)); vs0 = float(dp['VS0'])
VS = vs0 - Ip * rs
VGSp, VDSp = VS - dp['Vg_meas'], VS - dp['Vd_meas']
VGSp0, VDSp0 = vs0 - dp['Vg_meas'], vs0 - dp['Vd_meas']           # uncorrected (R_s = 0)

fig, ax = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
panels = ((ax[0], In, VGSn, VDSn, dn, mn, 'nMOS', '$V_{GS}$', '$V_{DS}$'),
          (ax[1], Ip, VGSp, VDSp, dp, mp, f'pMOS, R_s = {rs:.1f} $\\Omega$ corrected', '$V_{SG}$', '$V_{SD}$'))
for axx, I, VG, VD, d, m, tag, gl, dl in panels:
    vnom = d['VDS']
    for k, v in enumerate(vnom[vnom > 1e-6]):          # |V_DS| = 0 dropped (meter floor, no information)
        x = np.array([interp(VD[a], VG[a], v) for a in range(len(VG))])
        y = np.array([interp(VD[a], I[a], v) for a in range(len(VG))]) * 1e3
        plot_ax(axx, x, y, 'o-' if k < 10 else 's--', c=f'C{k % 10}', ms=3, lw=1.2, label=f'{v:.2f}',
                xlabel=f'{gl} at the transistor (V)', ylabel='$|I_D|$ (mA)',
                title=f"{m['device']} {m['W']}/{m['L']} {tag}")
    axx.set_yscale('log')
    axx.legend(title=f'{dl} (V)', fontsize=8, ncol=2, loc='lower right')
    axx.yaxis.set_tick_params(labelleft=True)
txt = (f"R_s = {rs:.1f} $\\Omega$ (expected: same as the\n"
       f"drain cryo line, fit {Rn:.1f} / {Rp:.1f} $\\Omega$\n"
       f"in the nMOS / pMOS runs); V_S0 = {vs0:.3f} V")
ax[1].text(0.02, 0.98, txt, transform=ax[1].transAxes, va='top', fontsize=9,
           bbox=dict(boxstyle='round', fc='white', alpha=0.85))
fig.suptitle(f"$|I_D|$ vs $|V_{{GS}}|$ (swept), every $|V_{{DS}}|$ (fixed, interpolated to nominal), "
             f"{mn['flavor']}, RT, mean of {dn['I'].shape[-1]} readings", fontsize=14)
fig.tight_layout()
out = os.path.dirname(os.path.abspath(args.pmos)) + '/figures'
os.makedirs(out, exist_ok=True)
fn = f"{out}/compare_{mn['device']}_nmos_{mp['device']}_pmos_IDvsVGS.png"
fig.savefig(fn, dpi=150)
print(f'saved {fn}; R_s used {rs:.2f} ohm (drain-line fits: nMOS {Rn:.2f}, pMOS {Rp:.2f})')
if args.show:
    plt.show()
