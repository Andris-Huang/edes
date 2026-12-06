"""11/08: why does ch0 / VDD18 not cancel the supply noise? Paired reads at full scale with autozero ON vs OFF.
    python ratio_diag.py [--vdd18 0.96] [--n 80]
Powers up (VDD18 0.96 V), loads 0xFFFE, then for each setting records <n> paired reads (2100 on ch0, 2701 on VDD18,
both NPLC 10, triggered together) and prints raw / VDD18 / ratio sigma, correlation, best linear-fit residual.
Saves /home/electron/data/DAC_11082026/ratio_diag.npz; powers down at the end. Autozero is restored ON.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np
from ratio_inl import Pair, K2701


def stats(r, tag):
    a, b = r[:, 0], r[:, 1]
    rho = np.corrcoef(a, b)[0, 1]
    beta = np.polyfit(b - b.mean(), a - a.mean(), 1)[0]
    res = (a - a.mean()) - beta * (b - b.mean())
    print(f'  {tag:14s}: dt {np.median(np.diff(r[:, 2]))*1e3:.0f} ms/pair, ch0 {a.std()*1e6:6.2f} uV, VDD18 {b.std()*1e6:6.2f} uV, '
          f'corr {rho:+.3f}, ratio x VDD18 {(a/b).std()*b.mean()*1e6:6.2f} uV, fit beta {beta:.3f} '
          f'(ideal {a.mean()/b.mean():.3f}) residual {res.std()*1e6:6.2f} uV', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, default=0.96)
    ap.add_argument('--n', type=int, default=80)
    a = ap.parse_args()
    import inl_vdd_sweep as sw
    d = sw.d
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC)
    k = d.Keithley2701(K2701); k.configure_V(1)
    fpga, dmm = sw.start(min(a.vdd18, 1.0), '2100', a.vdd18)
    A, Kw, Kq = dmm.instrument, k.instrument.write, k.instrument.query
    out = {}
    try:
        d.ramp(d.DAC, sw.steps_to(0.1, a.vdd18), fpga, dwell=0.6)
        sw.set_range(dmm, 1, '2100'); A.write('AVER:STAT OFF')
        P = Pair(dmm, k)
        fpga.binary[:] = [0] * 128; fpga.set_code(0, 0xFFFE); fpga.send(flush=True)
        time.sleep(10)
        print('ch0 / VDD18:', P.read()[:2])
        for az in ('ON', 'OFF'):
            A.write(f'ZERO:AUTO {az}'); Kw(f':SYST:AZER:STAT {az}')
            time.sleep(1)
            print(f'autozero {az}: 2100 {A.query("ZERO:AUTO?").strip()}, 2701 {Kq(":SYST:AZER:STAT?").strip()}')
            r = np.array([P.read() for _ in range(a.n)])
            out[f'az_{az}'] = r
            stats(r, f'autozero {az}')
            r2 = np.array([dmm.read() for _ in range(a.n // 2)])    # ch0 alone (2701 idle), same settings
            out[f'az_{az}_ch0only'] = r2
            print(f'  ch0 alone     : {r2.std()*1e6:6.2f} uV ({len(r2)} reads)', flush=True)
            d.check_psu(f'az {az}', fpga)
    finally:
        try:
            A.write('ZERO:AUTO ON'); Kw(':SYST:AZER:STAT ON')
        except Exception as e:
            print('could not restore autozero:', e)
        d.ramp(d.DAC, [x for x in (0.6, 0.3) if x < d.setpoint[d.DAC]], fpga, dwell=0.3)
        d.shutdown(fpga)
        d.check_psu('powered down')
    np.savez('/home/electron/data/DAC_11082026/ratio_diag.npz', **out)


if __name__ == '__main__':
    main()
