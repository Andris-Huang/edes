"""11/08: cryo-DAC ch0 INL/DNL at 4 K with VDD18 from a battery (Siglent CH2 off and unused), meter averaging +
chopped carry steps (same measurement and plot as filtered_inl.py).
    python battery_inl.py [--navg 10] [--cycles 8] [--noise 60]

VDD18 = a (degraded) 1.2 V battery wired by hand; the 2701 is removed. Siglent CH1 = VDD09 0.9 V (ramped up first,
watchdog on CH1); CH2 must be OFF the whole time (asserted at start and at every checkpoint).
The battery voltage is not measured directly: full scale is read at 0xFFFE (first on the 10 V range so >1.2 V
can't overload) and VDD18 = V(0xFFFE) * 2^16 / 0xFFFE; the ch0 range is then 1 V if that is < 1.15 V, else 10 V.
0xFFFE is re-read at every checkpoint to track battery drift (saved as 'vdd', used for the LSB).
Steps: noise (<noise> s of plain NPLC 10 reads at 0xFFFE, 20 s at 0x0000, filter off) -> 2100 repeating filter x<navg>
-> coarse INL (2 filtered reads / 1024 codes) -> carry DNL, n-1..n+2 cycled <cycles> times. Powers down CH1 at the end
(the battery stays on VDD18: disconnect it by hand).
Output: /home/electron/data/DAC_11082026/battery_vdd/{data,figures}, compared with the Siglent sweep point nearest
in VDD18 (20 mV grid).
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np
from filtered_inl import plot, analyse_new

OUT = '/home/electron/data/DAC_11082026/battery_vdd'
SETTLE, TOL, MAX_TRY = 2.0, 1.5e-3, 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--navg', type=int, default=10)
    ap.add_argument('--cycles', type=int, default=8)
    ap.add_argument('--noise', type=float, default=60)
    ap.add_argument('--settle-win', type=float, default=5, help='min, window for the drift fit')
    ap.add_argument('--settle-max', type=float, default=150, help='min, give up waiting after this')
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT + '/data', exist_ok=True); os.makedirs(OUT + '/figures', exist_ok=True)
    if not a.plot_only:
        measure(a)
    N = analyse_new(OUT)
    a.vdd18 = N['fs']
    a.old_vdd = round(round(N['fs'] / 0.02) * 0.02, 2)
    a.source = 'battery'
    plot(a, OUT)
    if not a.plot_only:
        import cryo_dac as d
        d.announce(f'Battery DAC scan succeeded, bit 15 D N L {N["dnl"][15]:+.1f} L S B')


def measure(a):
    import cryo_dac as d
    d.DMM = '2100'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both Siglent outputs off'
    d.setpoint[d.DAC] = 0.0

    def ch2_off(stage):
        if d.is_on(d.DAC):
            d.abort(f'{stage}: Siglent CH2 is on (VDD18 is the battery)', fpga)

    d.configure(d.CORE, 0.2)
    fpga = d.attach(configure_fpga=True)
    t0 = time.time()
    w = q = None
    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        ch2_off('CH1 up')
        dmm = d.open_dmm(10)
        q, w = dmm.instrument.query, dmm.instrument.write
        w('CONF:VOLT:DC 10'); w('INP:IMP:AUTO ON'); w('VOLT:DC:NPLC 10'); w('SAMP:COUN 1'); w('TRIG:COUN 1'); w('AVER:STAT OFF')
        time.sleep(0.5)
        d.start_shifting(fpga)

        def load(W):
            fpga.binary[:] = [0] * 128
            fpga.set_code(0, int(W))
            fpga.send(flush=True)

        def fs_robust(tag):
            """0xFFFE loaded repeatedly: a load error gives ~x1/2 (or less), never more, so take the highest value
            seen and require two loads that agree with it to 0.5 mV."""
            vals = []
            for k in range(10):                       # at least 6 loads (two misloads in a row happen), max 10
                load(0xFFFE); time.sleep(2)
                vals.append(float(np.median([dmm.read() for _ in range(2)])))
                top = max(vals)
                if k >= 5 and sum(abs(x - top) < 5e-4 for x in vals) >= 2:
                    print(f'  {tag}: 0xFFFE loads {[round(x*1e3, 2) for x in vals]} mV -> {top*1e3:.3f} mV', flush=True)
                    return top
            raise RuntimeError(f'{tag}: 0xFFFE did not load consistently: {vals}')

        v10 = fs_robust('full scale (10 V range)')
        rng = 1 if v10 < 1.15 * 0xFFFE / 2**16 else 10
        print(f'0xFFFE on the 10 V range: {v10*1e3:.2f} mV -> VDD18 ~ {v10*2**16/0xFFFE*1e3:.1f} mV; ch0 range {rng} V', flush=True)
        assert 0.6 < v10 < 1.6, f'full scale {v10:.3f} V: battery / wiring?'
        w(f'CONF:VOLT:DC {rng}'); w('INP:IMP:AUTO ON'); w('VOLT:DC:NPLC 10'); w('SAMP:COUN 1'); w('TRIG:COUN 1'); w('AVER:STAT OFF')
        time.sleep(0.5)
        assert q('INP:IMP:AUTO?').strip() == '1' and float(q('VOLT:DC:NPLC?')) == 10
        dmm.read()

        line, retries, vdd, vdd_t = {}, {}, [], []
        line.update(v0=0.0, g=v10 / 0xFFFE)            # provisional line from the robust full-scale read

        def meas(W, n=1, settle=SETTLE):
            # load errors are x2 / /2 jumps; INL (+ battery drift) is a few mV at most -> tolerance scales with the
            # expected value: max(1.5 mV, 2 %). If no attempt passes, keep the attempt closest to the line.
            tries = []
            for k in range(MAX_TRY):
                load(W)
                time.sleep(settle)
                r = [dmm.read() for _ in range(n)]
                if not line:
                    return r
                exp = line['v0'] + W * line['g']
                err = abs(np.median(r) - exp)
                if err < max(TOL, 0.02 * exp):
                    return r
                tries.append((err, r))
                retries[int(W)] = retries.get(int(W), 0) + 1
                print(f'    0x{W:04X}: {np.median(r)*1e3:.3f} mV, expected {exp*1e3:.3f} mV -> load error, reload ({k+1})')
            err, r = min(tries, key=lambda x: x[0])
            print(f'    0x{W:04X}: still off after {MAX_TRY} loads, kept the closest ({err*1e3:.3f} mV off)')
            return r

        def checkpoint(stage):
            d.check_psu(stage, fpga)
            ch2_off(stage)
            v = np.median(meas(0xFFFE, 1))
            vdd.append(v * 2**16 / 0xFFFE); vdd_t.append(time.time() - t0)
            print(f'    {stage}: VDD18 (from 0xFFFE) {vdd[-1]*1e3:.3f} mV', flush=True)

        # settle: hold 0xFFFE under load (VDD09 on, chain loaded) until the battery drift is < 1 LSB per 15 min
        lsb = v10 / 0xFFFE
        meas(0xFFFE, 1)
        st_t, st_v, ts, last = [], [], time.time(), 0
        while True:
            st_v.append(np.mean([dmm.read() for _ in range(3)])); st_t.append(time.time() - ts)
            tt, vv = np.array(st_t), np.array(st_v)
            win = tt > tt[-1] - a.settle_win * 60
            if tt[-1] > a.settle_win * 60 and win.sum() > 10:
                p = np.polyfit(tt[win] / 60, vv[win], 1)
                rate = p[0]                                       # V/min
                res = (vv[win] - np.polyval(p, tt[win] / 60)).std()
                if tt[-1] - last > 60:
                    last = tt[-1]
                    print(f'  settling {tt[-1]/60:5.1f} min: {vv[-1]*1e3:.4f} mV, drift {rate*1e6:+7.2f} uV/min '
                          f'({abs(rate)*15/lsb:.2f} LSB / 15 min), residual {res*1e6:.2f} uV', flush=True)
                    if tt[-1] - last < 1:
                        d.check_psu('settling', fpga); ch2_off('settling')
                if abs(rate) * 15 < lsb and res < 0.25 * lsb:
                    print(f'  settled after {tt[-1]/60:.1f} min: drift {rate*1e6:+.2f} uV/min', flush=True)
                    break
                if tt[-1] > a.settle_max * 60:
                    print(f'  WARNING: not settled after {a.settle_max} min (drift {rate*1e6:+.2f} uV/min), continuing',
                          flush=True)
                    break
            time.sleep(8)
        np.savez(OUT + '/data/settling.npz', t=np.array(st_t), v=np.array(st_v))

        # noise, plain NPLC 10 reads
        nf = []
        meas(0xFFFE, 1); time.sleep(6)                 # checked against the provisional line
        ts = time.time()
        while time.time() - ts < a.noise:
            nf.append(dmm.read())
        load(0x0000); time.sleep(8)
        nz = [dmm.read() for _ in range(int(20 / 0.4))]
        nf, nz = np.array(nf), np.array(nz)
        print(f'  noise (NPLC 10, no filter): 0xFFFE std {nf.std()*1e6:.2f} uV ({len(nf)} reads), '
              f'0x0000 std {nz.std()*1e6:.2f} uV', flush=True)

        w('AVER:TCON REP'); w(f'AVER:COUN {a.navg}'); w('AVER:STAT ON')
        time.sleep(0.5)
        assert q('AVER:STAT?').strip() == '1' and int(float(q('AVER:COUN?'))) == a.navg
        v0, vf = np.median(meas(0x0000, 2)), np.median(meas(0xFFFE, 2))
        line.update(v0=v0, g=(vf - v0) / 0xFFFE)
        print(f'  reference (filtered): 0x0000 {v0*1e3:.4f} mV, 0xFFFE {vf*1e3:.4f} mV')
        checkpoint('start')

        coarse_codes = np.r_[np.arange(0, 0x10000, 1024), 0xFFFF]
        coarse = []
        for i, W in enumerate(coarse_codes):
            coarse.append(meas(int(W), 2))
            if i % 16 == 0:
                print(f'  coarse {i:2d}/{len(coarse_codes)} 0x{W:04X}: {np.mean(coarse[-1])*1e3:9.4f} mV '
                      f'({(time.time()-t0)/60:.1f} min)', flush=True)
            if i % 4 == 0:                            # full-scale reference every 4 codes (drift correction)
                checkpoint(f'coarse 0x{W:04X}')
        checkpoint('coarse done')
        np.savez(OUT + '/data/ch0_sweep16.npz', vdd=np.array(vdd), vdd_t=np.array(vdd_t), coarse_codes=coarse_codes,
                 coarse=np.array(coarse), noise_codes=np.array([0xFFFE, 0x0000]),
                 noise=np.array([nf[:len(nz)], nz]), noise_fs=nf, noise_zero=nz, navg=a.navg, source='battery')

        rows, cvdd, ctime = [], [vdd[-1]], []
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
            checkpoint(f'carry j={j}')
            cvdd.append(vdd[-1])
            np.savez(OUT + '/data/ch0_carries.npz', j=np.array([x[0] for x in rows]), n=np.array([x[1] for x in rows]),
                     reads=np.array([x[2] for x in rows]), t=np.array(ctime), vdd=np.array(cvdd), navg=a.navg)
        np.savez(OUT + '/data/reloads.npz', codes=np.array(list(retries), int), reloads=np.array(list(retries.values()), int))
        print(f'load errors caught and reloaded: {sum(retries.values())}: '
              + ', '.join(f'0x{W:04X} x{k}' for W, k in retries.items()))
        print(f'VDD18 drift over the run: {(max(vdd)-min(vdd))*1e6:.1f} uV (min {min(vdd)*1e3:.3f}, max {max(vdd)*1e3:.3f} mV)')
        fpga.binary[:] = [0] * 128
        fpga.send(flush=True)
    except BaseException as e:
        d.shutdown(fpga)
        try:
            w('AVER:STAT OFF')
        except Exception:
            pass
        d.announce(f'Battery DAC scan aborted, {type(e).__name__}', fail=True)
        raise
    w('AVER:STAT OFF')
    d.shutdown(fpga)
    d.check_psu('powered down (battery still on VDD18)')
    print(f'measurement done in {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
