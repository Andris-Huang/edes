"""11/08: cryo-DAC ch0 INL/DNL at 4 K, ratiometric: ch0 / VDD18 read simultaneously (removes VDD18 supply noise).
    python ratio_inl.py [--vdd18 0.96] [--npair 8] [--cycles 4] [--plot-only]

Why: the ch0 noise (~32 uV at NPLC 10, ~1.3 LSB per chopped step even with 10x meter averaging) is VDD18 supply
drift: the R-2R output is VDD18 * code / 2^16, so it follows the supply. Measuring VDD18 at the same time and
using r = V(ch0) / V(VDD18) cancels it.
Meters: Keithley 2100 (USB) on ch0, Keithley 2701 (TCPIP .107) across VDD18; both 1 V range, NPLC 10, >10 GOhm,
no digital filter, autozero on. Each 'pair' = INIT on both (same instant to within a few ms), then FETC? from both.
Per load: flush-then-load, 2 s settle, <npair> pairs; the code's value is the mean of the pair ratios
(the raw ch0 / VDD18 means are kept too). Load errors (> 1.5 mV off the 0x0000-0xFFFE line) are reloaded.
  noise: 60 s of pairs at 0xFFFE (raw vs ratio sigma), 20 s at 0x0000
  coarse INL: every 1024 codes; INL vs the best-fit line of r(code), in LSB = fitted slope
  carry DNL (bit j, n -> n+1, n = m 2^(j+1) + 2^j - 1): n-1, n, n+1, n+2 cycled <cycles> times; DNL per cycle from
  the same cycle, mean +- s.e.; cycles with a bad neighbour bit-0 step (> 10 LSB) dropped.
Powers up from off, powers down at the end / on any error.
Output: /home/electron/data/DAC_11082026/ratio_vdd_<v>/{data,figures}; compares with the plain 11/08 sweep point.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np

ROOT = '/home/electron/data/DAC_11082026/'
OLD = '/home/electron/data/DAC_11072026/inl_vdd/'
K2701 = 'TCPIP::192.168.169.107::1394::SOCKET'
SETTLE, TOL, MAX_TRY = 2.0, 1.5e-3, 4


def folder(v):
    return ROOT + f'ratio_vdd_{v:.2f}'.replace('.', 'p')


class Pair:
    """ch0 on the 2100, VDD18 on the 2701, triggered together."""
    def __init__(self, dmm, k):
        self.a, self.k = dmm.instrument, k.instrument

    def read(self):
        t = time.time()
        self.a.write('INIT'); self.k.write(':INIT')
        va = float(self.a.query('FETC?'))
        vb = float(self.k.query(':FETC?').strip().split(',')[0].rstrip('VDC'))
        return va, vb, t


def measure_all(a, out):
    import inl_vdd_sweep as sw
    d = sw.d
    assert 0.8 <= a.vdd18 <= 1.05, '1 V ranges on both meters: VDD18 <= 1.05 V'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    k = d.Keithley2701(K2701)
    k.configure_V(1)
    kq = k.instrument.query
    assert kq(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF') and kq(':SENS:VOLT:DC:AVER:STAT?').strip() in ('0', 'OFF') \
        and float(kq(':SENS:VOLT:DC:NPLC?')) == 10, '2701 setup'
    fpga, dmm = sw.start(min(a.vdd18, 1.0), '2100', a.vdd18)
    t0 = time.time()
    try:
        d.ramp(d.DAC, sw.steps_to(0.1, a.vdd18), fpga, dwell=0.6)
        sw.set_range(dmm, 1, '2100')
        dmm.instrument.write('AVER:STAT OFF')
        assert dmm.instrument.query('AVER:STAT?').strip() == '0'
        P = Pair(dmm, k)
        va, vb, _ = P.read()
        psu = d.measure(d.DAC)[0]
        print(f'VDD18: 2701 {vb*1e3:.3f} mV, Siglent readback {psu*1e3:.0f} mV')
        assert abs(vb - psu) < 0.02, '2701 is not reading VDD18 (check wiring)'
        ts = time.time(); P.read(); print(f'pair read: {time.time()-ts:.2f} s')

        line, retries, vdd = {}, {}, []

        def load(W):
            fpga.binary[:] = [0] * 128
            fpga.set_code(0, int(W))
            fpga.send(flush=True)

        def meas(W, n, settle=SETTLE):
            for kk in range(MAX_TRY):
                load(W)
                time.sleep(settle)
                r = np.array([P.read() for _ in range(n)])          # (n, 3): ch0, VDD18, t
                if not line or abs(np.median(r[:, 0]) - (line['v0'] + W * line['g'])) < TOL:
                    return r
                retries[int(W)] = retries.get(int(W), 0) + 1
                print(f'    0x{W:04X}: {np.median(r[:, 0])*1e3:.3f} mV, expected {(line["v0"] + W*line["g"])*1e3:.3f} mV '
                      f'-> load error, reload ({kk+1})')
            print(f'    0x{W:04X}: still off after {MAX_TRY} loads, kept')
            return r

        def checkpoint(stage):
            d.check_psu(stage, fpga)
            vdd.append(d.measure(d.DAC)[0])

        r0, rf = meas(0x0000, 4), meas(0xFFFE, 4)
        line.update(v0=np.median(r0[:, 0]), g=(np.median(rf[:, 0]) - np.median(r0[:, 0])) / 0xFFFE)
        noise = {0xFFFE: meas(0xFFFE, int(60 / 0.52), 8.0), 0x0000: meas(0x0000, int(20 / 0.52), 8.0)}
        for W, r in noise.items():
            rat = r[:, 0] / r[:, 1]
            print(f'  noise 0x{W:04X}: ch0 std {r[:, 0].std()*1e6:.2f} uV, VDD18 std {r[:, 1].std()*1e6:.2f} uV, '
                  f'ratio std x VDD18 {rat.std()*r[:, 1].mean()*1e6:.2f} uV, corr {np.corrcoef(r[:, 0], r[:, 1])[0, 1]:+.3f}',
                  flush=True)
        checkpoint('after noise')

        coarse_codes = np.r_[np.arange(0, 0x10000, 1024), 0xFFFF]
        coarse = []
        for i, W in enumerate(coarse_codes):
            coarse.append(meas(int(W), a.npair))
            if i % 16 == 0:
                print(f'  coarse {i:2d}/{len(coarse_codes)} 0x{W:04X}: {coarse[-1][:, 0].mean()*1e3:9.4f} mV '
                      f'({(time.time()-t0)/60:.1f} min)', flush=True)
                checkpoint(f'coarse 0x{W:04X}')
        np.savez(out + '/data/ratio_coarse.npz', codes=coarse_codes, reads=np.array(coarse), vdd=np.array(vdd),
                 noise_fs=noise[0xFFFE], noise_zero=noise[0x0000], npair=a.npair)

        rows, cvdd = [], [d.measure(d.DAC)[0]]
        for j in range(16):
            m = (2**16 // 2**(j + 1) - 1) // 2
            n = min(max(m * 2**(j + 1) + 2**j - 1, 1), 0xFFFD)
            R = np.zeros((4, a.cycles, a.npair, 3))
            for c in range(a.cycles):
                for kk, W in enumerate((n - 1, n, n + 1, n + 2)):
                    R[kk, c] = meas(W, a.npair)
            rows.append((j, n, R))
            rat = (R[..., 0] / R[..., 1]).mean(-1)                    # (4, cycles)
            st = (rat[2] - rat[1]) * 2**16
            print(f'  j={j:2d} n=0x{n:04X}: ratio step {st.mean():8.3f} +- {st.std()/np.sqrt(a.cycles):.3f} (x VDD18/2^16), '
                  f'raw {(R[2, ..., 0].mean() - R[1, ..., 0].mean())*1e6:8.2f} uV ({(time.time()-t0)/60:.1f} min)', flush=True)
            d.check_psu(f'carry j={j}', fpga)
            cvdd.append(d.measure(d.DAC)[0])
            np.savez(out + '/data/ratio_carries.npz', j=np.array([x[0] for x in rows]), n=np.array([x[1] for x in rows]),
                     reads=np.array([x[2] for x in rows]), vdd=np.array(cvdd), npair=a.npair)   # saved after every bit
        np.savez(out + '/data/reloads.npz', codes=np.array(list(retries), int), reloads=np.array(list(retries.values()), int))
        print(f'load errors caught and reloaded: {sum(retries.values())}: '
              + ', '.join(f'0x{W:04X} x{kk}' for W, kk in retries.items()))
        fpga.binary[:] = [0] * 128
        fpga.send(flush=True)
    except BaseException as e:
        d.shutdown(fpga)
        d.announce(f'Ratiometric DAC scan aborted, {type(e).__name__}', fail=True)
        raise
    d.ramp(d.DAC, [x for x in (1.0, 0.6, 0.3) if x < d.setpoint[d.DAC]], fpga, dwell=0.3)
    d.shutdown(fpga)
    d.check_psu('powered down')
    print(f'measurement done in {(time.time()-t0)/60:.1f} min')


def analyse(out):
    C0 = np.load(out + '/data/ratio_coarse.npz')
    codes = C0['codes']
    rc = (C0['reads'][..., 0] / C0['reads'][..., 1]).mean(-1)      # mean ratio per code
    raw = C0['reads'][..., 0].mean(-1)
    fit = np.polyfit(codes, rc, 1)
    lsb_r = fit[0]                                                  # ratio per code (= 1/2^16 x gain)
    inl = (rc - np.polyval(fit, codes)) / lsb_r
    fr = np.polyfit(codes, raw, 1)
    inl_raw = (raw - np.polyval(fr, codes)) / fr[0]
    res = dict(codes=codes, inl=inl, inl_raw=inl_raw, gain=lsb_r * 2**16, vdd=float(C0['reads'][..., 1].mean()))
    nf, nz = C0['noise_fs'], C0['noise_zero']
    res['noise'] = dict(raw=nf[:, 0].std(), vdd=nf[:, 1].std(), ratio=(nf[:, 0] / nf[:, 1]).std() * nf[:, 1].mean(),
                        corr=np.corrcoef(nf[:, 0], nf[:, 1])[0, 1], zero=nz[:, 0].std())
    res['lsb_v'] = res['vdd'] / 2**16
    if os.path.exists(out + '/data/ratio_carries.npz'):
        C = np.load(out + '/data/ratio_carries.npz')
        R = C['reads']                                              # (bits, 4, cycles, npair, 3)
        rat = (R[..., 0] / R[..., 1]).mean(-1) / lsb_r              # (bits, 4, cycles) in LSB
        s_lo, s_c, s_hi = rat[:, 1] - rat[:, 0], rat[:, 2] - rat[:, 1], rat[:, 3] - rat[:, 2]
        b0 = np.median(np.r_[s_lo[1:].ravel(), s_hi[1:].ravel()])
        nb = len(C['j'])
        dnl, err, kept = np.full(nb, np.nan), np.full(nb, np.nan), np.zeros(nb, int)
        for g in range(nb):
            ok = np.ones(rat.shape[2], bool)
            if C['j'][g] > 0:
                ok = (np.abs(s_lo[g] - b0) < 10) & (np.abs(s_hi[g] - b0) < 10)
            x = s_c[g][ok] - 1
            kept[g] = len(x)
            if len(x):
                dnl[g] = x.mean()
                err[g] = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        rawm = R[..., 0].mean(-1)                                   # raw ch0 for comparison, LSB = VDD18/2^16
        dnl_raw = ((rawm[:, 2] - rawm[:, 1]).mean(-1)) / res['lsb_v'] - 1
        res.update(j=C['j'], dnl=dnl, err=err, kept=kept, cycles=rat.shape[2], b0=b0, dnl_raw=dnl_raw)
    return res


def plot(a, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax
    from compare_dacs import load
    big_plt_font()
    N = analyse(out)
    old_f = OLD + f'vdd_{a.vdd18:.2f}'.replace('.', 'p')
    O = load(old_f) if os.path.exists(old_f + '/data/ch0_carries.npz') else None
    lsb = N['lsb_v']; nz = N['noise']
    print(f'VDD18 {N["vdd"]*1e3:.2f} mV (2701), 1 LSB = {lsb*1e6:.2f} uV, gain {N["gain"]:.5f}')
    print(f'noise at 0xFFFE per pair: raw {nz["raw"]*1e6:.2f} uV ({nz["raw"]/lsb:.2f} LSB), VDD18 {nz["vdd"]*1e6:.2f} uV, '
          f'ratiometric {nz["ratio"]*1e6:.2f} uV ({nz["ratio"]/lsb:.3f} LSB), corr {nz["corr"]:+.3f}; 0x0000 {nz["zero"]*1e6:.2f} uV')
    print(f'INL {N["inl"].min():+.2f} .. {N["inl"].max():+.2f} LSB (raw ch0 {N["inl_raw"].min():+.2f} .. {N["inl_raw"].max():+.2f})')
    if 'dnl' in N:
        for g, j in enumerate(N['j']):
            print(f'  bit {j:2d}: DNL {N["dnl"][g]:+7.3f} +- {N["err"][g]:.3f} LSB ({N["kept"][g]}/{N["cycles"]} cycles), '
                  f'raw ch0 {N["dnl_raw"][g]:+6.2f}' + (f', 11/08 sweep {O["dnl_j"][j]:+6.2f}' if O else ''))

    fig, ax = plt.subplots(2, 1, figsize=(10, 11))
    if O:
        plot_ax(ax[0], O['codes'], O['inl'], 'o-', color='C1', lw=1, ms=3, label='11/08 sweep: ch0 only, 6 reads')
    plot_ax(ax[0], N['codes'], N['inl'], 'o-', color='C0', lw=1.2, ms=4,
            label=f'ratiometric ch0/VDD18, {a.npair} pairs/code', xlabel='code', ylabel='INL (LSB)',
            title=f'cryo-DAC ch0, 4 K, VDD18 = {a.vdd18:.2f} V: ratiometric INL / DNL')
    ax[0].axhline(0, color='k', lw=0.8)
    ax[0].set_xlim(0, 2**16)
    ax[0].legend(fontsize=10)
    if 'dnl' in N:
        jj = N['j']
        if O:
            plot_ax(ax[1], jj + 0.15, O['dnl_j'][jj], 's', color='C1', ms=6, label='11/08 sweep: ch0 only, 6 reads per code')
        ax[1].errorbar(jj - 0.15, N['dnl'], yerr=N['err'], fmt='o', color='C0', ms=6, capsize=3,
                       label=f'ratiometric, {N["cycles"]} chop cycles (error = s.e. over cycles)')
        ax[1].set_xticks(np.arange(16))
    ax[1].axhline(0, color='k', lw=0.8)
    plot_ax(ax[1], [], [], xlabel='carry bit j (step to code m$\\cdot 2^{j+1} + 2^j$)', ylabel='carry DNL (LSB)')
    ax[1].legend(fontsize=10, loc='upper left')
    ax[1].text(0.99, 0.03, f'fixed: VDD18 {a.vdd18:.2f} V, VDD09 0.9 V, T = 4 K, scan_clk 1 kHz; ch0: Keithley 2100, VDD18: Keithley 2701,\n'
               f'both NPLC 10, triggered together; per-read noise at full scale: ch0 {nz["raw"]/lsb:.2f} LSB, '
               f'ch0/VDD18 {nz["ratio"]/lsb:.3f} LSB; 1 LSB = {lsb*1e6:.1f} $\\mu$V',
               transform=ax[1].transAxes, ha='right', va='bottom', fontsize=8.5,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(out + '/figures/ratio_inl_dnl.png', dpi=150); fig.savefig(out + '/figures/ratio_inl_dnl.pdf')
    print('saved', out + '/figures/ratio_inl_dnl.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, default=0.96)
    ap.add_argument('--npair', type=int, default=8)
    ap.add_argument('--cycles', type=int, default=4)
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    out = folder(a.vdd18)
    os.makedirs(out + '/data', exist_ok=True); os.makedirs(out + '/figures', exist_ok=True)
    if not a.plot_only:
        measure_all(a, out)
    plot(a, out)
    if not a.plot_only:
        import cryo_dac as d
        N = analyse(out)
        d.announce(f'Ratiometric DAC scan succeeded, bit 15 D N L {N["dnl"][-1]:+.1f} L S B')
