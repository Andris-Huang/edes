"""11/08: cryo-DAC ch0 noise + Allan deviation at full scale with VDD18 from the (settled) battery, same protocol as the
11/08 Siglent run (allan_fs.py) and the Zotino run (zotino_allan.py): 300 s back-to-back reads at 0xFFFE + 60 s at
0x0000, Keithley 2100 NPLC 1, no filter, >10 GOhm, fixed range (10 V: full scale ~1.59 V > 1.2 V).
    python battery_allan.py [--duration 300] [--ref 60] [--nplc 1]

Adopts the running bench (CH1 = VDD09 on, Siglent CH2 off; FPGA not reconfigured), loads 0xFFFE robustly (a load
error reads ~x1/2 -> highest of >= 6 loads, then reload until the held code matches), and LEAVES THE BENCH ON at the end
(ch0 back at 0xFFFE so the battery load stays as during settling). Supply watchdog every 30 s.
Output: /home/electron/data/DAC_11082026/allan/battery_allan.npz (allan_fs.plot format) + plots.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11072026'))
import numpy as np

OUT = '/home/electron/data/DAC_11082026/allan/'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=300)
    ap.add_argument('--ref', type=float, default=60)
    ap.add_argument('--nplc', type=float, default=1)
    a = ap.parse_args()
    import cryo_dac as d
    d.DMM = '2100'
    assert d.is_on(d.CORE) and not d.is_on(d.DAC), 'expects CH1 (VDD09) on and Siglent CH2 off'
    d.setpoint[d.CORE] = float(d.psu.query(f'CH{d.CORE}:VOLT?')); d.setpoint[d.DAC] = 0.0
    fpga = d.attach(configure_fpga=False)
    d.check_psu('adopted', fpga)
    d.start_shifting(fpga)
    dmm = d.open_dmm(10)
    w, q = dmm.instrument.write, dmm.instrument.query
    w('CONF:VOLT:DC 10'); w('INP:IMP:AUTO ON'); w(f'VOLT:DC:NPLC {a.nplc}'); w('SAMP:COUN 1'); w('TRIG:COUN 1'); w('AVER:STAT OFF')
    time.sleep(0.5)
    assert q('INP:IMP:AUTO?').strip() == '1' and float(q('VOLT:DC:NPLC?')) == a.nplc and q('AVER:STAT?').strip() == '0'

    def load(W):
        fpga.binary[:] = [0] * 128
        fpga.set_code(0, int(W))
        fpga.send(flush=True)

    def load_fs():
        vals = []
        for k in range(10):
            load(0xFFFE); time.sleep(1.5)
            vals.append(float(np.median([dmm.read() for _ in range(5)])))
            if k >= 5 and sum(abs(x - max(vals)) < 5e-4 for x in vals) >= 2:
                break
        top = max(vals)
        for k in range(10):
            load(0xFFFE); time.sleep(1.5)
            v = float(np.median([dmm.read() for _ in range(5)]))
            if abs(v - top) < 5e-4:
                return top, vals
        raise RuntimeError(f'0xFFFE would not stay loaded: {vals}')

    res = {}
    try:
        for code, dur, key in ((0xFFFE, a.duration, 'fs'), (0x0000, a.ref, 'zero')):
            if code == 0xFFFE:
                top, vals = load_fs()
                print(f'0xFFFE loads {[round(x*1e3, 2) for x in vals]} mV -> {top*1e3:.3f} mV', flush=True)
            else:
                load(0x0000)
            time.sleep(20)
            t, v, t0, last = [], [], time.time(), time.time()
            while time.time() - t0 < dur:
                v.append(dmm.read()); t.append(time.time() - t0)
                if time.time() - last > 30:
                    d.check_psu(f'0x{code:04X} {time.time()-t0:.0f} s', fpga); last = time.time()
            t, v = np.array(t), np.array(v)
            res[key] = (t, v, code)
            print(f'  0x{code:04X}: {len(v)} reads in {t[-1]:.0f} s ({len(v)/t[-1]:.1f}/s), mean {v.mean()*1e3:.4f} mV, '
                  f'std {v.std()*1e6:.2f} uV', flush=True)
    finally:
        try:
            load_fs()                          # keep the battery load as during settling
            print('bench LEFT ON, ch0 back at 0xFFFE')
        except Exception as e:
            print('could not reload 0xFFFE:', e)
    fs = res['fs'][1].mean() * 2**16 / 0xFFFE
    os.makedirs(OUT, exist_ok=True)
    f = OUT + 'battery_allan.npz'
    np.savez(f, vdd18=fs, nplc=a.nplc, lsb=fs / 2**16, name=f'cryo-DAC ch0 at 4 K, VDD18 = {fs:.3f} V (battery)',
             fixed=f'fixed: VDD18 {fs:.4f} V (settled alkaline cell), VDD09 0.9 V, T = 4 K; Keithley 2100 10 V range,',
             **{f'{k}_t': r[0] for k, r in res.items()}, **{f'{k}_v': r[1] for k, r in res.items()},
             **{f'{k}_code': r[2] for k, r in res.items()}, fs_vdd=fs, zero_vdd=fs)
    from allan_fs import plot
    plot(f)


if __name__ == '__main__':
    main()
