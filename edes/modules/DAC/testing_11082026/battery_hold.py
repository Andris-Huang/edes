"""11/08: keep the battery-powered cryo-DAC loaded (VDD09 on, ch0 = 0xFFFE) and log the VDD18 settling.
    python battery_hold.py [--hours 6] [--win 60]

Adopts the running bench left on by battery_inl.py (CH1 = VDD09 0.9 V on, Siglent CH2 off - VDD18 is the battery;
FPGA not reconfigured). Loads 0xFFFE (robust: highest of several loads), then reads ch0 on the Keithley 2100
(10 V range, NPLC 10, no filter, >10 GOhm) every ~10 s (mean of 3 reads) and prints once a minute:
the drift rate over the last 10 min and the total change predicted over a <win>-min run (rate x win) vs the
2.4 uV meter floor. Supply watchdog once a minute (aborts = power-down). Ctrl-C ends the logging but LEAVES THE BENCH
ON (as asked). Output: /home/electron/data/DAC_11082026/battery_hold.npz (rewritten every minute).
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np

OUT = '/home/electron/data/DAC_11082026/battery_hold.npz'
FLOOR = 2.4e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=6)
    ap.add_argument('--win', type=float, default=60, help='min, length of a full INL/DNL run')
    a = ap.parse_args()
    import cryo_dac as d
    d.DMM = '2100'
    assert d.is_on(d.CORE) and not d.is_on(d.DAC), 'expects CH1 (VDD09) on and Siglent CH2 off'
    d.setpoint[d.CORE] = float(d.psu.query(f'CH{d.CORE}:VOLT?'))
    d.setpoint[d.DAC] = 0.0
    assert abs(d.setpoint[d.CORE] - d.V_CORE) < 1e-3
    fpga = d.attach(configure_fpga=False)
    d.check_psu('adopted', fpga)
    d.start_shifting(fpga)
    dmm = d.open_dmm(10)
    w, q = dmm.instrument.write, dmm.instrument.query
    w('CONF:VOLT:DC 10'); w('INP:IMP:AUTO ON'); w('VOLT:DC:NPLC 10'); w('SAMP:COUN 1'); w('TRIG:COUN 1'); w('AVER:STAT OFF')
    time.sleep(0.5)
    assert q('INP:IMP:AUTO?').strip() == '1' and float(q('VOLT:DC:NPLC?')) == 10 and q('AVER:STAT?').strip() == '0'

    def load(W):
        fpga.binary[:] = [0] * 128
        fpga.set_code(0, int(W))
        fpga.send(flush=True)

    vals = []
    for k in range(10):                       # a load error reads ~x1/2: keep the highest, need 2 agreeing
        load(0xFFFE); time.sleep(2)
        vals.append(float(np.median([dmm.read() for _ in range(2)])))
        if k >= 5 and sum(abs(x - max(vals)) < 5e-4 for x in vals) >= 2:
            break
    top = max(vals)
    while True:                               # make sure the code finally sitting there is the good one
        load(0xFFFE); time.sleep(2)
        v = float(np.median([dmm.read() for _ in range(2)]))
        if abs(v - top) < 5e-4:
            break
    lsb = top / 0xFFFE
    print(f'0xFFFE loads {[round(x*1e3, 2) for x in vals]} mV -> holding at {v*1e3:.4f} mV (1 LSB {lsb*1e6:.2f} uV)',
          flush=True)

    t, vv, t0, last = [], [], time.time(), 0
    try:
        while time.time() - t0 < a.hours * 3600:
            vv.append(np.mean([dmm.read() for _ in range(3)])); t.append(time.time() - t0)
            if t[-1] - last >= 60:
                last = t[-1]
                d.check_psu(f'hold {t[-1]/60:.0f} min', fpga)
                tt, x = np.array(t) / 60, np.array(vv)
                win = tt > tt[-1] - 10
                if win.sum() > 10:
                    p = np.polyfit(tt[win], x[win], 1)
                    res = (x[win] - np.polyval(p, tt[win])).std()
                    print(f'  {tt[-1]:6.1f} min: {x[-1]*1e3:.4f} mV, drift (last 10 min) {p[0]*1e6:+7.3f} uV/min -> '
                          f'{abs(p[0])*a.win*1e6:6.1f} uV per {a.win:.0f}-min run ({abs(p[0])*a.win/FLOOR:5.1f} x floor, '
                          f'{abs(p[0])*a.win/lsb:.2f} LSB), residual {res*1e6:.2f} uV', flush=True)
                np.savez(OUT, t=np.array(t), v=np.array(vv), lsb=lsb)
            time.sleep(7)
    except KeyboardInterrupt:
        print('logging stopped by user; bench LEFT ON (VDD09 on, ch0 = 0xFFFE, battery on VDD18)')
    np.savez(OUT, t=np.array(t), v=np.array(vv), lsb=lsb)


if __name__ == '__main__':
    main()
