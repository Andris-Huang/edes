"""Plot a hemt_iv.py file:  python plot_hemt.py <npz> [--show]
transfer: (a) I_D vs V_G per V_D, (b) g_m = dI_D/dV_G;  output: (a) I_D vs measured V_D per V_G, (b) R_D = (dI_D/dV_D)^-1."""
import argparse, json
import numpy as np
import matplotlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz'); ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    if not a.show:
        matplotlib.use('Agg')
    else:
        matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax, title_case_figure
    big_plt_font()
    d = np.load(a.npz)
    kind = str(d['kind']); meta = json.loads(str(d['meta']))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    if kind == 'transfer':
        for k, vd in enumerate(np.unique(d['vd_set'])):
            s = d['vd_set'] == vd
            vg, i = d['vg'][s], d['i'][s]
            plot_ax(ax[0], vg, i * 1e3, '.-', c=f'C{k}', label=f'$V_D$ = {vd:.1f} V')
            if len(vg) > 2:
                plot_ax(ax[1], vg, np.gradient(i, vg) * 1e3, '.-', c=f'C{k}')
        ax[0].set_xlabel('$V_G$ (V)'); ax[0].set_ylabel('$I_D$ (mA)'); ax[0].set_title('(a) Transfer')
        ax[1].set_xlabel('$V_G$ (V)'); ax[1].set_ylabel('$g_m$ (mS)'); ax[1].set_title('(b) Transconductance')
    else:
        for k, vg in enumerate(np.unique(d['vg_set'])):
            s = d['vg_set'] == vg
            # Rigol V readback sometimes returns the previous step's value (12/04): use the setpoint unless the
            # supply is at its current limit (then the drain sags below the setpoint)
            i = d['i'][s]
            vd = np.where(i > 0.95 * float(meta['cc']), d['vd'][s], d['vd_set'][s])
            plot_ax(ax[0], vd, i * 1e3, '.-', c=f'C{k % 10}', label=f'$V_G$ = {vg:+.1f} V')
            if len(vd) > 2:
                with np.errstate(divide='ignore', invalid='ignore'):
                    plot_ax(ax[1], vd, 1e-3 / np.gradient(i, vd), '.-', c=f'C{k % 10}')
        ax[0].set_xlabel('$V_D$ (V)'); ax[0].set_ylabel('$I_D$ (mA)'); ax[0].set_title('(a) Output')
        ax[1].set_xlabel('$V_D$ (V)'); ax[1].set_ylabel('$R_D$ (k$\\Omega$)'); ax[1].set_title('(b) Output Resistance')
        ax[1].set_yscale('log')
    ax[0].legend(fontsize='small')
    title_case_figure(fig)
    fig.text(0.01, -0.02, f'{meta["device"]} at room temperature, drain Rigol DP822A CH1, gate Zotino ch {meta["channel"]}; '
             f'I_D from {meta["imeter"]}, '
             + ('V_D = setpoint (readback where current-limited)' if kind == 'output' else f'V_D from {meta["vd"]}')
             + f', V_G from {meta["vg"]}.', fontsize='small')
    fig.tight_layout()
    png = a.npz.replace('.npz', '.png'); fig.savefig(png, dpi=150, bbox_inches='tight'); print('saved', png)
    if a.show:
        from edes.utils.show import enable_copy
        enable_copy(fig); plt.show()


if __name__ == '__main__':
    main()
