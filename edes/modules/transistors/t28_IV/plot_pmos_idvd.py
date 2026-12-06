"""Default pMOS IV plot (user 12/03/2026): I_D vs measured V_SD at each V_SG.

    python plot_pmos_idvd.py <run.npz> [--show] [--cmap viridis] [--legend | --colorbar]

V_SD and V_SG come from the MEASURED voltages: V_S = VDD09 on the 2701 (Vs_meas; older files: V_S0),
V_D = Agilent (Vd_meas), V_G = gate readback (Vg_meas). Many V_SG rows (fine sweep) -> one colour per V_SG with a
colour bar; few rows (quick sweep) -> legend. Error bars = +-1 std of the N_avg readings.
The figure goes to <run dir>/figures/<run name>_IDVD.png.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
from edes.utils.plotting import big_plt_font, title_case_figure


def load(fn):
    z = np.load(fn, allow_pickle=True)
    I = np.abs(z['I'])                                  # (nG, nD, N_avg) A
    Vd, Vg = z['Vd_meas'], z['Vg_meas']
    Vs = z['Vs_meas'] if 'Vs_meas' in z.files and np.isfinite(z['Vs_meas']).any() else np.full_like(Vd, float(z['VS0']))
    meta = json.loads(str(z['meta'])) if 'meta' in z.files else {}
    comp = bool(z['comp']) if 'comp' in z.files else False
    return dict(I=I, VSD=Vs - Vd, VSG=Vs - Vg, Vs=Vs, VSG_nom=z['VGS'], VSD_nom=z['VDS'], meta=meta, comp=comp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz'); ap.add_argument('--show', action='store_true'); ap.add_argument('--cmap', default='viridis')
    g = ap.add_mutually_exclusive_group(); g.add_argument('--legend', action='store_true'); g.add_argument('--colorbar', action='store_true')
    a = ap.parse_args()
    matplotlib.use('TkAgg' if a.show else 'Agg')
    import matplotlib.pyplot as plt
    big_plt_font()
    r = load(a.npz)
    I, VSD, VSG = r['I'], r['VSD'], r['VSG']
    rows = [k for k in range(I.shape[0]) if np.isfinite(I[k]).any()]
    if not rows:
        sys.exit('no data')
    use_cbar = a.colorbar or (not a.legend and len(rows) > 10)
    name = os.path.splitext(os.path.basename(a.npz))[0]
    fig, ax = plt.subplots(figsize=(9, 7.2))
    vsg_row = np.array([np.nanmean(VSG[k]) for k in rows])
    cmap = plt.get_cmap(a.cmap); norm = matplotlib.colors.Normalize(vsg_row.min(), vsg_row.max())
    for j, k in enumerate(rows):
        m = np.isfinite(I[k]).all(-1)
        y, e = I[k][m].mean(-1) * 1e3, I[k][m].std(-1) * 1e3
        kw = dict(color=cmap(norm(vsg_row[j]))) if use_cbar else dict(label=f'{vsg_row[j]:.2f} V')
        ax.errorbar(VSD[k][m], y, yerr=e, marker='o', ms=3, lw=1.2, capsize=2, **kw)
    if use_cbar:
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        fig.colorbar(sm, ax=ax).set_label('Measured $V_{SG}$ (V)')
    else:
        ax.legend(title='$V_{SG}$', fontsize=11, ncol=2)
    ax.set_xlabel('Measured $V_{SD}$ (V)'); ax.set_ylabel('$|I_D|$ (mA)')
    dev = r['meta'].get('device', ''); cond = r['meta'].get('cond', '')
    ax.set_title(f'{dev} pMOS Output Curves, {cond}')
    ax.grid(alpha=0.3)
    preset = r['meta'].get('preset', '')
    cap = (f'$\\bf{{{dev}\\ I_D\\ vs\\ V_{{SD}}\\ at\\ each\\ V_{{SG}}.}}$ {preset.capitalize()} sweep, '
           f'{"with" if r["comp"] else "without"} compensation; axes and colours use the measured $V_S$ (2701), '
           f'$V_D$ (Agilent), $V_G$ (readback).\nMeasured $V_S$ {np.nanmean(r["Vs"]):.3f} V '
           f'(range {np.nanmin(r["Vs"]):.3f}-{np.nanmax(r["Vs"]):.3f} V). Error bars: $\\pm$1 std of '
           f'{I.shape[-1]} readings.')
    fig.subplots_adjust(bottom=0.22)
    fig.text(0.02, 0.02, cap, fontsize=11, va='bottom', ha='left', wrap=True)
    title_case_figure(fig)
    out = os.path.join(os.path.dirname(os.path.abspath(a.npz)), 'figures'); os.makedirs(out, exist_ok=True)
    png = os.path.join(out, f'{name}_IDVD.png'); fig.savefig(png, dpi=150); print(png)
    if a.show:
        from edes.utils.show import enable_copy
        enable_copy(fig); plt.show()


if __name__ == '__main__':
    main()
