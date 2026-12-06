"""11/08: cryo-DAC ch0 INL/DNL at 4 K, one VDD18 (best = 0.96 V), with meter averaging + chopped carry steps.
    python filtered_inl.py [--vdd18 0.96] [--navg 10] [--cycles 8] [--plot-only]

Why: at NPLC 10 a single read has sigma ~32 uV (~2.2 LSB at 0.96 V), mostly VDD18 supply noise that follows the
output (Allan 11/08: bump at 0.2-0.3 s from a ~1.6 Hz line, ~11 uV flat over 1-20 s), so the 11/08 carry DNL has
~1 LSB of noise in it.
How:
  * Keithley 2100: NPLC 10 + repeating digital filter (AVER:TCON REP, AVER:COUN <navg>): each read = mean of
    <navg> fresh NPLC-10 conversions (~<navg>/6 s), started after the load + 2 s settle.
  * carry DNL (bit j, step n -> n+1, n = m 2^(j+1) + 2^j - 1): the four codes n-1, n, n+1, n+2 are loaded in turn,
    one filtered read each, and the whole cycle is repeated <cycles> times. The DNL per cycle is
    V(n+1) - V(n) from the same cycle (reads ~4 s apart, so slow drift cancels); DNL = mean over cycles,
    error = std / sqrt(cycles). Cycles with a neighbour bit-0 step > 10 LSB off the median (small load error
    under the 1.5 mV reload threshold) are dropped.
  * coarse INL: every 1024 codes, 2 filtered reads; noise: 30 filtered reads at 0xFFFE, 10 at 0x0000.
Same load / reload rules as testing_11052026/ch0_inl_scan.py (flush-then-load, > 1.5 mV off the 0x0000-0xFFFE
line -> reload). Powers up from off, powers down at the end / on any error; the filter is switched off again.
Output: /home/electron/data/DAC_11082026/filtered_vdd_<v>/{data,figures}; compares with the unfiltered
11/08 point /home/electron/data/DAC_11072026/inl_vdd/vdd_<v>.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np

ROOT = '/home/electron/data/DAC_11082026/'
OLD = '/home/electron/data/DAC_11072026/inl_vdd/'
SETTLE, TOL, MAX_TRY = 2.0, 1.5e-3, 4


def folder(v):
    return ROOT + f'filtered_vdd_{v:.2f}'.replace('.', 'p')


def measure_all(a, out):
    import inl_vdd_sweep as sw
    d = sw.d
    assert 0.8 <= a.vdd18 <= 1.3
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    fpga, dmm = sw.start(min(a.vdd18, 1.0), '2100', a.vdd18)
    q, w = dmm.instrument.query, dmm.instrument.write
    t0 = time.time()
    try:
        d.ramp(d.DAC, sw.steps_to(0.1, a.vdd18), fpga, dwell=0.6)
        sw.set_range(dmm, sw.dmm_range(a.vdd18), '2100')
        w('AVER:TCON REP'); w(f'AVER:COUN {a.navg}'); w('AVER:STAT ON')
        time.sleep(0.5)
        assert q('AVER:TCON?').strip().startswith('REP') and int(float(q('AVER:COUN?'))) == a.navg \
            and q('AVER:STAT?').strip() == '1' and q('SYST:ERR?').startswith('+0'), 'filter setup'
        ts = time.time(); dmm.read()
        print(f'ch0 meter: NPLC 10, repeating filter x{a.navg}: {time.time()-ts:.2f} s per read')

        line, retries, vdd = {}, {}, []

        def load(W):
            fpga.binary[:] = [0] * 128
            fpga.set_code(0, int(W))
            fpga.send(flush=True)

        def meas(W, n=1, settle=SETTLE):
            for k in range(MAX_TRY):
                load(W)
                time.sleep(settle)
                r = [dmm.read() for _ in range(n)]
                if not line or abs(np.median(r) - (line['v0'] + W * line['g'])) < TOL:
                    return r
                retries[int(W)] = retries.get(int(W), 0) + 1
                print(f'    0x{W:04X}: {np.median(r)*1e3:.3f} mV, expected {(line["v0"] + W*line["g"])*1e3:.3f} mV '
                      f'-> load error, reload ({k+1})')
            print(f'    0x{W:04X}: still off after {MAX_TRY} loads, kept')
            return r

        def checkpoint(stage):
            d.check_psu(stage, fpga)
            vdd.append(d.measure(d.DAC)[0])

        v0, vf = np.median(meas(0x0000, 2)), np.median(meas(0xFFFE, 2))
        line.update(v0=v0, g=(vf - v0) / 0xFFFE)
        print(f'  reference: 0x0000 {v0*1e3:.4f} mV, 0xFFFE {vf*1e3:.4f} mV')
        noise = {0xFFFE: np.array(meas(0xFFFE, 30, 8.0)), 0x0000: np.array(meas(0x0000, 10, 8.0))}
        for W, r in noise.items():
            print(f'  noise 0x{W:04X}: mean {r.mean()*1e3:.4f} mV, std {r.std()*1e6:.2f} uV ({len(r)} filtered reads)')
        checkpoint('after noise')

        coarse_codes = np.r_[np.arange(0, 0x10000, 1024), 0xFFFF]
        coarse = []
        for i, W in enumerate(coarse_codes):
            coarse.append(meas(int(W), 2))
            if i % 16 == 0:
                print(f'  coarse {i:2d}/{len(coarse_codes)} 0x{W:04X}: {np.mean(coarse[-1])*1e3:9.4f} mV '
                      f'({(time.time()-t0)/60:.1f} min)', flush=True)
                checkpoint(f'coarse 0x{W:04X}')
        np.savez(out + '/data/ch0_sweep16.npz', vdd=np.array(vdd), coarse_codes=coarse_codes, coarse=np.array(coarse),
                 noise_codes=np.array(list(noise)), noise=np.array([noise[0xFFFE][:10], noise[0x0000]]),
                 noise_fs=noise[0xFFFE], navg=a.navg)

        rows, cvdd, ctime = [], [d.measure(d.DAC)[0]], []
        for j in range(16):
            m = (2**16 // 2**(j + 1) - 1) // 2
            n = min(max(m * 2**(j + 1) + 2**j - 1, 1), 0xFFFD)
            r = np.zeros((4, a.cycles)); tt = np.zeros((4, a.cycles))
            for c in range(a.cycles):
                for k, W in enumerate((n - 1, n, n + 1, n + 2)):
                    r[k, c] = meas(W)[0]; tt[k, c] = time.time() - t0
            rows.append((j, n, r)); ctime.append(tt)
            st = (r[2] - r[1]) * 1e6
            print(f'  j={j:2d} n=0x{n:04X}: step {st.mean():9.2f} +- {st.std()/np.sqrt(a.cycles):5.2f} uV '
                  f'({a.cycles} cycles, {(time.time()-t0)/60:.1f} min)', flush=True)
            d.check_psu(f'carry j={j}', fpga)
            cvdd.append(d.measure(d.DAC)[0])
        np.savez(out + '/data/ch0_carries.npz', j=np.array([x[0] for x in rows]), n=np.array([x[1] for x in rows]),
                 reads=np.array([x[2] for x in rows]), t=np.array(ctime), vdd=np.array(cvdd), navg=a.navg)
        np.savez(out + '/data/reloads.npz', codes=np.array(list(retries), int), reloads=np.array(list(retries.values()), int))
        print(f'load errors caught and reloaded: {sum(retries.values())}: '
              + ', '.join(f'0x{W:04X} x{k}' for W, k in retries.items()))
        fpga.binary[:] = [0] * 128
        fpga.send(flush=True)
    except BaseException as e:
        d.shutdown(fpga)
        try:
            w('AVER:STAT OFF')
        except Exception:
            pass
        d.announce(f'Filtered DAC scan aborted, {type(e).__name__}', fail=True)
        raise
    w('AVER:STAT OFF')
    d.ramp(d.DAC, [x for x in (1.0, 0.6, 0.3) if x < d.setpoint[d.DAC]], fpga, dwell=0.3)
    d.shutdown(fpga)
    d.check_psu('powered down')
    print(f'measurement done in {(time.time()-t0)/60:.1f} min')


def analyse_new(out):
    S, C = np.load(out + '/data/ch0_sweep16.npz'), np.load(out + '/data/ch0_carries.npz')
    fs = float(C['vdd'].mean()); lsb = fs / 2**16
    codes, v = S['coarse_codes'], S['coarse'].mean(1)
    fit = np.polyfit(codes, v, 1)
    inl = (v - np.polyval(fit, codes)) / lsb
    R = C['reads'] / lsb                                   # (16, 4, cycles)
    s_lo, s_c, s_hi = R[:, 1] - R[:, 0], R[:, 2] - R[:, 1], R[:, 3] - R[:, 2]
    b0 = np.median(np.r_[s_lo[1:].ravel(), s_hi[1:].ravel()])
    dnl, err, kept = np.zeros(16), np.zeros(16), np.zeros(16, int)
    for g in range(16):
        ok = np.ones(R.shape[2], bool)
        if g > 0:                                          # neighbour bit-0 steps sane in this cycle
            ok = (np.abs(s_lo[g] - b0) < 10) & (np.abs(s_hi[g] - b0) < 10)
        x = s_c[g][ok] - 1
        dnl[g], err[g], kept[g] = x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan, len(x)
    return dict(fs=fs, lsb=lsb, codes=codes, inl=inl, dnl=dnl, err=err, kept=kept, b0=b0,
                noise_fs=S['noise_fs'], noise0=S['noise'][1], navg=int(S['navg']), cycles=R.shape[2])


def plot(a, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax
    from compare_dacs import load
    big_plt_font()
    N = analyse_new(out)
    old_f = OLD + f'vdd_{getattr(a, "old_vdd", a.vdd18):.2f}'.replace('.', 'p')
    O = load(old_f) if os.path.exists(old_f + '/data/ch0_carries.npz') else None
    lsb = N['lsb']
    sf, s0 = N['noise_fs'].std() / lsb, N['noise0'].std() / lsb
    print(f'VDD18 {N["fs"]:.3f} V, 1 LSB = {lsb*1e6:.2f} uV; filtered read sigma: FS {sf:.2f} LSB, zero {s0:.3f} LSB; '
          f'bit-0 step median {N["b0"]:.3f} LSB')
    print(f'INL {N["inl"].min():+.1f} .. {N["inl"].max():+.1f} LSB' +
          (f' (unfiltered {O["inl"].min():+.1f} .. {O["inl"].max():+.1f})' if O else ''))
    for j in range(16):
        print(f'  bit {j:2d}: DNL {N["dnl"][j]:+7.2f} +- {N["err"][j]:.2f} LSB ({N["kept"][j]}/{N["cycles"]} cycles)'
              + (f'   unfiltered {O["dnl_j"][j]:+7.2f}' if O else ''))

    fig, ax = plt.subplots(2, 1, figsize=(10, 11))
    if O:
        plot_ax(ax[0], O['codes'], O['inl'], 'o-', color='C1', lw=1, ms=3,
                label=f'11/08 sweep (Siglent, VDD18 {getattr(a, "old_vdd", a.vdd18):.2f} V): 6 reads, no filter (read $\\sigma$ {np.median(O["sd"]):.1f} LSB)')
    plot_ax(ax[0], N['codes'], N['inl'], 'o-', color='C0', lw=1.2, ms=4,
            label=f'filtered: 2 reads x {N["navg"]} avg (read $\\sigma$ {sf:.2f} LSB at full scale)',
            xlabel='code', ylabel='INL (LSB)',
            title=f'cryo-DAC ch0, 4 K, VDD18 = {a.vdd18:.3f} V ({getattr(a, "source", "Siglent")}): INL / DNL with meter averaging')
    ax[0].axhline(0, color='k', lw=0.8)
    ax[0].set_xlim(0, 2**16)
    ax[0].legend(fontsize=10)
    jj = np.arange(16)
    if O:
        plot_ax(ax[1], jj + 0.12, O['dnl_j'], 's', color='C1', ms=6, label='11/08 sweep: 6 reads per code, no filter')
    ax[1].errorbar(jj - 0.12, N['dnl'], yerr=N['err'], fmt='o', color='C0', ms=6, capsize=3,
                   label=f'filtered + chopped: {N["cycles"]} cycles of n-1, n, n+1, n+2 (error = s.e. over cycles)')
    ax[1].axhline(0, color='k', lw=0.8)
    plot_ax(ax[1], [], [], xlabel='carry bit j (step to code m$\\cdot 2^{j+1} + 2^j$)', ylabel='carry DNL (LSB)')
    ax[1].set_xticks(jj)
    ax[1].legend(fontsize=10, loc='upper left')
    ax[1].text(0.99, 0.03, f'fixed: VDD18 {a.vdd18:.3f} V ({getattr(a, "source", "Siglent")}), VDD09 0.9 V, T = 4 K, scan_clk 1 kHz; Keithley 2100 NPLC 10,\n'
               f'repeating filter x{N["navg"]} per read (~{N["navg"]/6:.1f} s), 2 s settle; 1 LSB = {lsb*1e6:.1f} $\\mu$V',
               transform=ax[1].transAxes, ha='right', va='bottom', fontsize=9,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(out + '/figures/filtered_inl_dnl.png', dpi=150); fig.savefig(out + '/figures/filtered_inl_dnl.pdf')
    print('saved', out + '/figures/filtered_inl_dnl.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, default=0.96)
    ap.add_argument('--navg', type=int, default=10)
    ap.add_argument('--cycles', type=int, default=8)
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    out = folder(a.vdd18)
    os.makedirs(out + '/data', exist_ok=True); os.makedirs(out + '/figures', exist_ok=True)
    if not a.plot_only:
        measure_all(a, out)
    plot(a, out)
    if not a.plot_only:
        import cryo_dac as d
        N = analyse_new(out)
        d.announce(f'Filtered DAC scan succeeded, bit 15 D N L {N["dnl"][15]:+.1f} L S B')
