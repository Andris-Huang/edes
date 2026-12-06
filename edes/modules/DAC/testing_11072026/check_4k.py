"""11/07 cryo-DAC at 4 K: low-voltage wiring check (Siglent CH1 = VDD09, CH2 = VDD18).
    python check_4k.py [--vdd18 1.0] [--dmm 2100|2701]

Same steps and protection as testing_11052026/cryo_dac.py check (CC 10 mA, setpoint caps, watchdog on
collapse / CC bit / CH2 without CH1), but scan-chain errors with CH1 alone do NOT abort (the chain lost
bits at RT on 11/06): the returned bits are printed so a stuck/absent scan_out shows up, then CH2 is
ramped 0.2 -> VDD18 and ch0 (Keithley 2100, --dmm 2701 for the 2701) is read at even codes with flush-then-load (FPGA.send(flush=True)).
Pass: CH1 and CH2 draw no readable current, ch0(0x0000) ~ 0 and ch0(0xFFFE) ~ VDD18.
Leaves both on (CH1 0.9 V, CH2 VDD18) if ch0 follows the rail, otherwise powers off.
Data: /home/electron/data/DAC_11072026/data/check_4k.{npz,log}.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'testing_11052026'))
import numpy as np
import cryo_dac as d

ROOT = '/home/electron/data/DAC_11072026/'
DATA = ROOT + 'data/'
CODES = (0x0000, 0x4000, 0x8000, 0xC000, 0xFFFE)     # even codes: flushed load never toggles scan_out


def chain_bits(fpga):
    rng = np.random.default_rng(11)
    zeros = np.zeros(128, int)
    pats = [zeros, rng.integers(0, 2, 128), np.array([1, 1, 1, 1, 0, 0, 0, 0] * 16), np.ones(128, int), zeros]
    prev, rows = None, []
    for p in pats:
        back = d.shift(fpga, p)
        if prev is not None:
            err = int((back != prev).sum())
            print(f'  expected {"".join(map(str, prev[:48]))}..\n'
                  f'       got {"".join(map(str, back[:48]))}..  {err:3d} errors, {back.mean()*100:3.0f} % ones')
            rows.append((err, back.mean()))
        prev = p
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, default=1.0)
    ap.add_argument('--dmm', choices=('2100', '2701'), default='2100', help='meter on ch0 (11/07: Keithley 2100)')
    a = ap.parse_args()
    assert 0.2 < a.vdd18 <= 1.0, 'this check stays at VDD18 <= 1.0 V'
    d.V_CAP[d.DAC] = 1.0
    d.DMM = a.dmm
    os.makedirs(DATA, exist_ok=True)
    psu = d.psu
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    assert d.status() >> 2 & 3 == 1, 'SPD3303X-E not in independent mode'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)          # supplies off: safe to reload the bitfile
    dmm = d.open_dmm(1)
    if a.dmm == '2100':                           # the IV bench leaves it at 10 samples / trigger
        dmm.instrument.write('SAMP:COUN 1'); dmm.instrument.write('TRIG:COUN 1')
        assert float(dmm.instrument.query('SAMP:COUN?')) == 1
        print('ch0 meter:', dmm.instrument.query('CONF?').strip())
    log = {'vdd18': a.vdd18, 'codes': np.array(CODES)}
    try:
        print('--- 1. CH1 (VDD09) alone, 0.2 -> 0.9 V; ch0 should stay ~0')
        log['ch1_ramp'] = np.array(d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga, each=lambda: (dmm.read(),)))
        for r in log['ch1_ramp']:
            print(f'  CH1 {r[0]:.2f} V -> reads {r[1]:.3f} V {r[2]*1e3:.0f} mA, ch0 {r[5]*1e3:8.3f} mV')
        print('--- 2. scan chain at CH1 0.9 V (CH2 off): returned bits vs previous load')
        d.start_shifting(fpga)
        log['chain'] = chain_bits(fpga)
        d.check_psu('after chain', fpga)

        def ch0_codes():
            vals = []
            for W in CODES:
                fpga.binary[:] = [0] * 128
                fpga.set_code(0, W)
                fpga.send(flush=True)
                time.sleep(1.0)
                vals.append(np.median([dmm.read() for _ in range(3)]))
            fpga.binary[:] = [0] * 128
            fpga.send(flush=True)
            return tuple(vals)

        steps = [v for v in (0.2, 0.4, 0.6, 0.8, 0.9, 1.0) if v < a.vdd18 - 1e-6] + [a.vdd18]
        print(f'--- 3. CH2 (VDD18) {steps[0]} -> {steps[-1]} V with CH1 0.9 V; ch0 at ' +
              ' / '.join(f'0x{W:04X}' for W in CODES))
        log['ch2_ramp'] = np.array(d.ramp(d.DAC, steps, fpga, each=ch0_codes))
        for r in log['ch2_ramp']:
            ideal = np.array(CODES) / 65536 * r[3]
            print(f'  CH2 {r[0]:.2f} V (reads {r[3]:.3f} V {r[4]*1e3:.0f} mA): ch0 ' +
                  '  '.join(f'{v*1e3:7.2f}' for v in r[5:]) + ' mV   ideal ' +
                  '  '.join(f'{v*1e3:7.2f}' for v in ideal))
        fpga.board.static(0, 0, 0)
    except BaseException:
        d.shutdown(fpga)
        raise
    finally:
        np.savez(DATA + 'check_4k.npz', **log)
    last = log['ch2_ramp'][-1]
    v0, vfs, vdd = last[5], last[-1], last[3]
    if abs(v0) > 0.01 or abs(vfs / vdd - 1) > 0.1:
        d.abort(f'ch0 does not follow VDD18 (0x0000 {v0*1e3:.1f} mV, 0xFFFE {vfs*1e3:.1f} mV, VDD18 {vdd:.3f} V)', fpga)
    print(f'WIRING OK: no supply current, ch0 0 -> {vfs/vdd:.3f} x VDD18. Left on: CH1 0.9 V, CH2 {a.vdd18} V')
    d.announce(f'DAC 4 K check succeeded, full scale {vfs/vdd:.3f} of VDD')


if __name__ == '__main__':
    main()
