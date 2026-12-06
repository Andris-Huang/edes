"""|I_D| vs |V_GS| at the transistor for several devices, one panel each, series resistance corrected.
    python plot_transfer_all.py file1.npz:RS1 file2.npz:RS2 ... [--out name] [--show]

Correction (RS = source-line resistance the meters don't see; the drain meter senses at the chip):
  nMOS: V_S = |I| R_s (chip ground return), V_GS = V_g - V_S, V_DS = V_d - V_S
  pMOS: V_S = V_S0 - |I| R_s (VDD09 line),  V_SG = V_S - V_g, V_SD = V_S - V_d
R_s used on 11/06/2026: pMOS 13.3 ohm (= drain cryo line, supply->meter fits 13.4/13.2 ohm), nMOS ~2 ohm (M5 vs M6
width comparison at V_GS 0.9 V, low V_DS; 0-2 ohm range). Every curve is interpolated to the nominal |V_DS|;
|V_DS| = 0 is left out (meter floor).
"""
import argparse, json, os
import numpy as np
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+', help='path.npz:Rs_ohm')
ap.add_argument('--out', default='transfer_all'); ap.add_argument('--show', action='store_true')
ap.add_argument('--labels', nargs='+', default=None, help='panel tags, e.g. 293K 4.8K'); ap.add_argument('--cond', default='RT')
ap.add_argument('--overlay', nargs='+', default=[], help='PANEL:path.npz:Rs_ohm - extra run drawn on panel PANEL (0-based) '
                'as open diamonds, colour matched by V_DS (e.g. a finer re-sweep of one region)')
ap.add_argument('--overlay-label', default='finer re-sweep')
ap.add_argument('--xlim', type=float, nargs=2, default=None); ap.add_argument('--ylim', type=float, nargs=2, default=None)
ap.add_argument('--outdir', default=None, help='figure folder (default: <first file dir>/figures)')
args = ap.parse_args()
if args.show:
    os.environ.setdefault('DISPLAY', ':1'); matplotlib.use('TkAgg')
else:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edes.utils.plotting import big_plt_font, plot_ax

big_plt_font()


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


def load(spec):
    path, rs = spec.rsplit(':', 1); rs = float(rs)
    d = np.load(path, allow_pickle=True); m = json.loads(str(d['meta']))
    I = np.abs(d['I'].mean(-1)); Vg, Vd = d['Vg_meas'], d['Vd_meas']
    if m['polarity'] == 'nmos':
        VS = I * rs; VG, VD = Vg - VS, Vd - VS; gl, dl = '$V_{GS}$', '$V_{DS}$'; extra = ''
    else:
        vs0 = float(d['VS0']); VS = vs0 - I * rs; VG, VD = VS - Vg, VS - Vd; gl, dl = '$V_{SG}$', '$V_{SD}$'
        extra = f', V_S0 = {vs0:.3f} V'
    return d, m, rs, I, VG, VD, gl, dl, extra


def curve(VG, VD, I, v):
    x = np.array([interp(VD[a], VG[a], v) for a in range(len(VG))])
    y = np.array([interp(VD[a], I[a], v) for a in range(len(VG))]) * 1e3
    return x, y


fig, ax = plt.subplots(1, len(args.files), figsize=(7 * len(args.files), 7), sharey=True)
ax = np.atleast_1d(ax)
for j, (axx, spec) in enumerate(zip(ax, args.files)):
    d, m, rs, I, VG, VD, gl, dl, extra = load(spec)
    vnom = d['VDS'][d['VDS'] > 1e-6]
    for k, v in enumerate(vnom):
        x, y = curve(VG, VD, I, v)
        plot_ax(axx, x, y, 'o-' if k < 10 else 's--', c=f'C{k % 10}', ms=3, lw=1.2, label=f'{v:.2f}',
                xlabel=f'{gl} at the transistor (V)', ylabel='$|I_D|$ (mA)',
                title=f"{m['device']} {m['W']}/{m['L']} {m['polarity']}" + (f" {args.labels[j]}" if args.labels else '') + f", R_s = {rs:g} $\\Omega$")
    for ov in args.overlay:
        pj, ospec = ov.split(':', 1)
        if int(pj) != j:
            continue
        od, om, ors, oI, oVG, oVD = load(ospec)[:6]
        for n, v in enumerate(od['VDS'][od['VDS'] > 1e-6]):
            k = int(np.argmin(np.abs(vnom - v)))
            if abs(vnom[k] - v) > 1e-6:
                continue
            x, y = curve(oVG, oVD, oI, v)
            axx.plot(x, y, 'D', mfc='none', mec=f'C{k % 10}', ms=4, mew=0.9, lw=0,
                     label=args.overlay_label if n == 0 else None)
    if args.xlim:
        axx.set_xlim(*args.xlim)
    if args.ylim:
        axx.set_ylim(*args.ylim)
    axx.set_yscale('log'); axx.yaxis.set_tick_params(labelleft=True)
    axx.legend(title=f'{dl} (V)', fontsize=8, ncol=2, loc='lower right')
    axx.text(0.02, 0.98, f"max $|I_D|$ {np.nanmax(I)*1e3:.1f} mA{extra}", transform=axx.transAxes, va='top',
             fontsize=10, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
fig.suptitle('$|I_D|$ vs $|V_{GS}|$ (swept), every $|V_{DS}|$ (fixed, interpolated to nominal), at the transistor\n'
             f'(source-line resistance corrected), ulvt, {args.cond}, mean of 10 readings', fontsize=14 if len(args.files) > 1 else 9)
fig.tight_layout()
out = args.outdir or os.path.dirname(os.path.abspath(args.files[0].rsplit(':', 1)[0])) + '/figures'
os.makedirs(out, exist_ok=True)
fn = f'{out}/{args.out}.png'
fig.savefig(fn, dpi=150)
print('saved', fn)
if args.show:
    plt.show()
