"""11/07 cryo-DAC at 4 K: quick coarse ch0 transfer curve at one VDD18, with read noise at every point.
    python coarse_scan.py [--vdd18 1.0] [--step 1024] [--nread 6] [--dmm 2100|2701]

ch0 at every <step> codes (+0xFFFF), each loaded with flush-then-load and read <nread> times after a 2 s settle;
a load > 1.5 mV off the line through 0x0000/0xFFFE (measured first) is a chain load error and is reloaded
(up to 4x). Plot: transfer curve = mean of the reads, +-1 sigma shaded, sigma and sigma/mean labelled;
deviation from the best-fit line (INL, LSB) with +-1 sigma. Starts from both off or adopts running supplies
(inl_vdd_sweep.start); LEAVES THE SUPPLIES ON (CH1 0.9 V, CH2 VDD18) so the VDD sweep can follow.
Output: /home/electron/data/DAC_11072026/coarse_vdd_<v>/{coarse.npz, coarse.png/pdf}.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np
sw = d = None                  # instruments: imported in main() only (cryo_dac connects to the Siglent on import)
SWEEP_ROOT = '/home/electron/data/DAC_11072026/inl_vdd/'

SETTLE, TOL, MAX_TRY = 2.0, 1.5e-3, 4


def scan(fpga, dmm, codes, nread):
    line, reloads, reads = {}, {}, []

    def measure(W):
        for k in range(MAX_TRY):
            fpga.binary[:] = [0] * 128
            fpga.set_code(0, int(W))
            fpga.send(flush=True)
            time.sleep(SETTLE)
            r = [dmm.read() for _ in range(nread)]
            if not line or abs(np.median(r) - (line['v0'] + W * line['g'])) < TOL:
                return r
            reloads[int(W)] = reloads.get(int(W), 0) + 1
            print(f'    0x{W:04X}: {np.median(r)*1e3:.3f} mV, expected {(line["v0"] + W*line["g"])*1e3:.3f} mV -> reload')
        print(f'    0x{W:04X}: still off after {MAX_TRY} loads, kept')
        return r

    v0, vf = np.median(measure(0x0000)), np.median(measure(0xFFFE))
    line.update(v0=v0, g=(vf - v0) / 0xFFFE)
    print(f'  reference: 0x0000 {v0*1e3:.3f} mV, 0xFFFE {vf*1e3:.3f} mV')
    t0 = time.time()
    for i, W in enumerate(codes):
        reads.append(measure(W))
        if i % 8 == 0:
            r = np.array(reads[-1])
            print(f'  {i:3d}/{len(codes)} 0x{W:04X}: {r.mean()*1e3:9.3f} mV  sigma {r.std()*1e6:6.1f} uV '
                  f'({(time.time()-t0)/60:.1f} min)')
            d.check_psu(f'0x{W:04X}', fpga)
    fpga.binary[:] = [0] * 128
    fpga.send(flush=True)
    return np.array(reads), reloads


def carry_dnl(cf, lsb):
    """DNL at every code from a carry measurement (ch0_carries.npz of ch0_inl_scan): the step n -> n+1
    switches on bit j = trailing ones of n, so DNL depends only on j. Returns codes n, DNL(n), per-j mean,
    per-j min/max over the measured places, the measured (n, DNL) points and the read sigma (V) of those codes."""
    sys.path.insert(0, os.path.join(HERE, '..', 'testing_10292026'))
    from ch0_clean import read_mask, masked_stats
    C = np.load(cf)
    m, sd = masked_stats(C['reads'], read_mask(C['reads'], lsb))      # (groups, 4 codes)
    step = (m[:, 2] - m[:, 1]) / lsb - 1
    dnl_j = np.array([step[C['j'] == j].mean() for j in range(16)])
    lo_j = np.array([step[C['j'] == j].min() for j in range(16)])
    hi_j = np.array([step[C['j'] == j].max() for j in range(16)])
    n = np.arange(2**16 - 1)
    tr = np.zeros_like(n)
    k = n.copy()
    while np.any(k & 1):
        one = (k & 1).astype(bool)
        tr[one] += 1
        k = np.where(one, k >> 1, k)
    return n, dnl_j[tr], dnl_j, lo_j[tr], hi_j[tr], (C['n'], step), np.median(sd[:, 1:3])


def plot(f, carries=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax
    big_plt_font()
    S = np.load(f)
    codes, raw, vdd = S['codes'], S['reads'], float(S['vdd'])
    lsb = vdd / 2**16
    v, sd = raw.mean(1), raw.std(1)
    fit = np.polyfit(codes, v, 1)
    inl = (v - np.polyval(fit, codes)) / lsb
    rel = sd[codes > 0x0800] / v[codes > 0x0800]
    fixed = (f'swept: ch0 code (every {codes[1]-codes[0]}), fixed: VDD18 {vdd:.2f} V (Siglent readback, 10 mV res.), VDD09 0.90 V, T = 4 K\n'
             f'{raw.shape[1]} reads per code (NPLC 10), flush-then-load, {int(S["n_reloads"])} reloads')

    fig, ax = plt.subplots(3 if carries else 2, 1, figsize=(11, 15 if carries else 10))
    ax[0].sharex(ax[1])
    a = ax[0]
    plot_ax(a, codes, codes * lsb, '--', color='k', lw=1.5, label=f'ideal, FS = VDD18', zorder=1)
    a.fill_between(codes, v - sd, v + sd, color='C0', alpha=0.35, lw=0, zorder=2)
    plot_ax(a, codes, v, 'o-', color='C0', lw=1.2, ms=3, zorder=3,
            label=f'mean of {raw.shape[1]} reads, $\\pm1\\sigma$ shaded\n'
                  f'$\\sigma$ median {np.median(sd)*1e6:.1f} $\\mu$V = {np.median(sd)/lsb:.2f} LSB, '
                  f'$\\sigma$/mean median {np.median(rel):.1e}',
            xlabel='', ylabel='ch0 output (V)', title=f'DAC ch0 coarse transfer curve, VDD18 = {vdd:.3f} V')
    a.legend(loc='upper left', fontsize=11)
    a.text(0.98, 0.03, fixed, transform=a.transAxes, ha='right', va='bottom', fontsize=10,
           bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    a = ax[1]
    a.fill_between(codes, inl - sd / lsb, inl + sd / lsb, color='C0', alpha=0.35, lw=0)
    plot_ax(a, codes, inl, 'o-', color='C0', lw=1.2, ms=3, label='mean, $\\pm1\\sigma$ shaded',
            xlabel='code', ylabel='INL vs best-fit line (LSB)',
            title=f'INL {inl.min():+.1f} .. {inl.max():+.1f} LSB, gain {100*(fit[0]/lsb-1):+.2f} % vs FS = VDD18, '
                  f'offset {fit[1]*1e3:+.3f} mV')
    a.axhline(0, color='k', lw=1)
    a.text(0.01, 0.03, f'1 LSB = VDD18 / $2^{{16}}$ = {lsb*1e6:.1f} $\\mu$V', transform=a.transAxes, fontsize=10,
           bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    a.set_xlim(0, 2**16)
    if carries:
        a.set_xlabel('')
        n, dnl, dnl_j, lo, hi, (mn, mstep), sd_c = carry_dnl(carries, lsb)
        jm = np.array([int(np.log2(((int(x) + 1) & ~int(x)))) for x in mn])     # bit switched on at n -> n+1
        lo_j = np.array([mstep[jm == j].min() for j in range(16)])
        hi_j = np.array([mstep[jm == j].max() for j in range(16)])
        a = ax[2]
        a.fill_between(np.arange(16), lo_j, hi_j, color='C0', alpha=0.35, lw=0)
        plot_ax(a, np.arange(16), dnl_j, 'o-', color='C0', lw=1.2, ms=5, label='mean per bit (shaded: min..max over places)')
        plot_ax(a, jm, mstep, 'x', color='C1', ms=6, label='each measured carry step n -> n+1',
                xlabel='carry bit j (step switches bit j on, bits below off)', ylabel='DNL (LSB)',
                title=f'DNL at the carries: {dnl_j.min():+.1f} .. {dnl_j.max():+.1f} LSB '
                      f'(every code: |DNL| < 1 for {np.mean(np.abs(dnl) < 1)*100:.0f} %)')
        a.axhline(0, color='k', lw=1)
        a.set_xticks(range(16))
        a.text(0.01, 0.97, f'read $\\sigma$ at the carry codes {sd_c*1e6:.1f} $\\mu$V = {sd_c/lsb:.2f} LSB\n'
               f'bit j carry happens at codes n = m$\\cdot 2^{{j+1}}$ + $2^j$ - 1',
               transform=a.transAxes, ha='left', va='top', fontsize=10,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
        a.legend(loc='center left', fontsize=10)
    fig.tight_layout()
    stem = f.replace('.npz', '_dnl' if carries else '')
    png = stem + '.png'
    fig.savefig(png, dpi=150)
    fig.savefig(stem + '.pdf')
    print(f'INL {inl.min():+.2f} .. {inl.max():+.2f} LSB, gain {100*(fit[0]/lsb-1):+.3f} %, offset {fit[1]*1e3:+.3f} mV, '
          f'sigma median {np.median(sd)*1e6:.1f} uV, sigma/mean median {np.median(rel):.2e}')
    print('saved', png)
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, default=1.0)
    ap.add_argument('--step', type=int, default=1024)
    ap.add_argument('--nread', type=int, default=6)
    ap.add_argument('--dmm', choices=('2100', '2701'), default='2100')
    ap.add_argument('--plot-only', action='store_true')
    ap.add_argument('--carries', help='ch0_carries.npz to add the DNL panel (plot-only), "auto" = inl_vdd/vdd_<v>/data')
    a = ap.parse_args()
    out = f'/home/electron/data/DAC_11072026/coarse_vdd_' + f'{a.vdd18:.2f}'.replace('.', 'p') + '/'
    f = out + 'coarse.npz'
    if a.plot_only:
        c = a.carries
        if c == 'auto':
            c = SWEEP_ROOT + 'vdd_' + f'{a.vdd18:.2f}'.replace('.', 'p') + '/data/ch0_carries.npz'
        return plot(f, c)
    global sw, d
    import inl_vdd_sweep as sw
    d = sw.d
    assert 0.6 <= a.vdd18 <= 1.8
    os.makedirs(out, exist_ok=True)
    fpga, dmm = sw.start(min(a.vdd18, 1.0), a.dmm, a.vdd18)
    try:
        d.ramp(d.DAC, sw.steps_to(d.setpoint[d.DAC], a.vdd18) if d.is_on(d.DAC) else sw.steps_to(0.1, a.vdd18),
               fpga, dwell=0.6)
        sw.set_range(dmm, sw.dmm_range(a.vdd18), a.dmm)
        codes = np.r_[np.arange(0, 0x10000, a.step), 0xFFFF]
        vdd0 = d.measure(d.DAC)[0]
        reads, reloads = scan(fpga, dmm, codes, a.nread)
        vdd = np.mean([vdd0, d.check_psu('after scan', fpga)[d.DAC][0]])
    except BaseException as e:
        d.shutdown(fpga)
        d.announce(f'DAC coarse scan aborted, {type(e).__name__}', fail=True)
        raise
    np.savez(f, codes=codes, reads=reads, vdd=vdd, setpoint=a.vdd18, n_reloads=sum(reloads.values()),
             reload_codes=np.array(list(reloads), int), dmm=a.dmm, dmm_range=sw.dmm_range(a.vdd18))
    print(f'{sum(reloads.values())} reloads; supplies left ON: CH1 0.9 V, CH2 {a.vdd18} V')
    plot(f)
    subprocess_beep()


def subprocess_beep():
    import subprocess
    subprocess.run([os.path.expanduser('~/.claude/announce.sh')])


if __name__ == '__main__':
    main()
