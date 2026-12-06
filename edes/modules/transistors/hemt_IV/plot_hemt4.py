"""4-panel HEMT summary with error bars:  python plot_hemt4.py <transfer.npz> <output.npz> [--show]
(a) I_D vs V_G, (b) g_m vs V_G, (c) I_D vs V_D, (d) R_D vs V_D. Error bars = std of the per-point I_D readings
(i_std, 1 sigma), propagated through the central differences for g_m and R_D (older files without i_std: no bars)."""
import argparse, json
import numpy as np
import matplotlib


def deriv(y, x, sy):
    """dy/dx (np.gradient) and its 1-sigma error from independent point errors sy"""
    d = np.gradient(y, x)
    e = np.empty_like(d)
    if len(x) > 2:
        e[1:-1] = np.hypot(sy[2:], sy[:-2]) / (x[2:] - x[:-2])
    e[0] = np.hypot(sy[1], sy[0]) / (x[1] - x[0]); e[-1] = np.hypot(sy[-1], sy[-2]) / (x[-1] - x[-2])
    return d, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('transfer'); ap.add_argument('output'); ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    matplotlib.use('TkAgg' if a.show else 'Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax_errbar, title_case_figure
    big_plt_font()
    tr, out = np.load(a.transfer), np.load(a.output)
    meta = json.loads(str(tr['meta']))
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    ax = ax.ravel()

    def err(d, s):
        return d['i_std'][s] if 'i_std' in d.files else np.zeros(s.sum())

    for k, vd in enumerate(np.unique(tr['vd_set'])):
        s = tr['vd_set'] == vd
        vg, i, si = tr['vg'][s], tr['i'][s], err(tr, s)
        plot_ax_errbar(ax[0], vg, i * 1e3, si * 1e3, fmt='.-', c=f'C{k}', label=f'$V_D$ = {vd:.1f} V')
        gm, sg = deriv(i, vg, si)
        plot_ax_errbar(ax[1], vg, gm * 1e3, sg * 1e3, fmt='.-', c=f'C{k}')
    ax[0].set_yscale('log'); ax[0].set_xlabel('$V_G$ (V)'); ax[0].set_ylabel('$I_D$ (mA)'); ax[0].set_title('(a) Transfer')
    ax[0].legend(fontsize='small')
    ax[1].set_xlabel('$V_G$ (V)'); ax[1].set_ylabel('$g_m$ (mS)'); ax[1].set_title('(b) Transconductance')

    for k, vg0 in enumerate(np.unique(out['vg_set'])):
        s = out['vg_set'] == vg0
        i, si = out['i'][s], err(out, s)
        if 'vd_chip' in out.files and float(meta.get('rfeed', 0) or 0) > 0:
            vd = out['vd_chip'][s]                                                  # board feed resistance compensated
        else:
            vd = np.where(i > 0.95 * float(meta['cc']), out['vd'][s], out['vd_set'][s])   # setpoint unless current-limited
        plot_ax_errbar(ax[2], vd, i * 1e3, si * 1e3, fmt='.-', c=f'C{k % 10}', label=f'$V_G$ = {vg0:+.2f} V')
        gds, sgd = deriv(i, vd, si)
        ok = gds > 0
        rd = 1 / gds[ok]; srd = sgd[ok] / gds[ok] ** 2
        plot_ax_errbar(ax[3], vd[ok], rd / 1e3, srd / 1e3, fmt='.-', c=f'C{k % 10}')
    ax[2].set_xlabel('$V_D$ (V)'); ax[2].set_ylabel('$I_D$ (mA)'); ax[2].set_title('(c) Output'); ax[2].legend(fontsize='small')
    ax[3].set_yscale('log'); ax[3].set_xlabel('$V_D$ (V)'); ax[3].set_ylabel('$R_D$ (k$\\Omega$)')
    ax[3].set_title('(d) Output Resistance')
    title_case_figure(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    n = meta.get('navg', '?')
    fig.text(0.01, 0.005,
             f"$\\bf{{{meta['device']}\\ DC\\ characteristics\\ at\\ room\\ temperature.}}$ "
             f"(a) I_D vs V_G and (b) g_m = dI_D/dV_G at fixed V_D; (c) I_D vs V_D and (d) R_D = (dI_D/dV_D)$^{{-1}}$ at fixed V_G.\n"
             + (f"Error bars: 1 std of {n} I_D readings per point, propagated to g_m and R_D. " if 'i_std' in tr.files
                else f"No error bars (per-point std not recorded; mean of {n} readings). ")
             + f"Gate Zotino ch {meta['channel']} "
             f"(0-indexed), drain Rigol DP822A CH1 (V_D = setpoint), I_D Keithley 2100.", fontsize='small', va='bottom')
    png = a.output.replace('.npz', '_4panel.png')
    fig.savefig(png, dpi=150, bbox_inches='tight'); print('saved', png)
    if a.show:
        from edes.utils.show import enable_copy
        enable_copy(fig); plt.show()


if __name__ == '__main__':
    main()
