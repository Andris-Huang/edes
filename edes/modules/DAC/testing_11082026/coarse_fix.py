"""11/08: remeasure misloaded coarse codes of the battery run (bench left on by battery_inl.py / battery_hold.py).
    python coarse_fix.py 0xF400 [0xF000 0xF800 ...]

Same reading as the sweep (Keithley 2100 10 V range, NPLC 10, x<navg> repeating filter, 2 reads, 2 s settle).
Each code is loaded up to 6 times; a load is accepted if it is within 2 mV of the best-fit line of the other coarse
points (true INL here is < ~1.5 mV; load errors are >= several mV). The accepted reads replace the old ones in
ch0_sweep16.npz (old values kept as coarse_orig). Leaves the bench ON with ch0 back at 0xFFFE, filter off.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np

F = '/home/electron/data/DAC_11082026/battery_vdd/data/ch0_sweep16.npz'


def main(codes):
    import cryo_dac as d
    d.DMM = '2100'
    assert d.is_on(d.CORE) and not d.is_on(d.DAC)
    d.setpoint[d.CORE] = float(d.psu.query(f'CH{d.CORE}:VOLT?')); d.setpoint[d.DAC] = 0.0
    fpga = d.attach(configure_fpga=False)
    d.check_psu('adopted', fpga)
    d.start_shifting(fpga)
    S = dict(np.load(F))
    c, r = S['coarse_codes'], S['coarse']
    navg = int(S['navg'])
    good = ~np.isin(c, codes)
    p = np.polyfit(c[good], r[good].mean(1), 1)
    dmm = d.open_dmm(10)
    w, q = dmm.instrument.write, dmm.instrument.query
    w('CONF:VOLT:DC 10'); w('INP:IMP:AUTO ON'); w('VOLT:DC:NPLC 10'); w('SAMP:COUN 1'); w('TRIG:COUN 1')
    w('AVER:TCON REP'); w(f'AVER:COUN {navg}'); w('AVER:STAT ON'); time.sleep(0.5)
    assert q('AVER:STAT?').strip() == '1'

    def load(W):
        fpga.binary[:] = [0] * 128
        fpga.set_code(0, int(W))
        fpga.send(flush=True)
    try:
        if 'coarse_orig' not in S:
            S['coarse_orig'] = r.copy()
        for W in codes:
            exp = np.polyval(p, W)
            for k in range(6):
                load(W); time.sleep(2.0)
                rr = [dmm.read() for _ in range(r.shape[1])]
                off = np.mean(rr) - exp
                print(f'  0x{W:04X} load {k+1}: {np.mean(rr)*1e3:.4f} mV ({off*1e3:+.3f} mV from the line)', flush=True)
                if abs(off) < 2e-3:
                    break
            else:
                print(f'  0x{W:04X}: no load within 2 mV, left unchanged'); continue
            i = int(np.flatnonzero(c == W)[0])
            print(f'  0x{W:04X}: {r[i].mean()*1e3:.4f} -> {np.mean(rr)*1e3:.4f} mV')
            S['coarse'][i] = rr
        np.savez(F, **S)
        print('saved', F)
    finally:
        w('AVER:STAT OFF')
        for k in range(8):                       # back to full scale (battery load as during settling)
            load(0xFFFE); time.sleep(1.5)
            if abs(dmm.read() - np.polyval(p, 0xFFFE)) < 2e-3:
                break
        print('bench LEFT ON, ch0 back at 0xFFFE, filter off')


if __name__ == '__main__':
    main([int(x, 16) for x in sys.argv[1:]])
