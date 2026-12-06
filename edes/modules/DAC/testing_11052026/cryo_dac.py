"""Cryo-DAC in the cryo chamber (still at RT), powered from the Siglent SPD3303X-E:
    python cryo_dac.py <step> [args]

  check        low-voltage connection check: CH1 alone ramped 0.2 -> 0.9 V, scan-chain readback,
               then CH2 ramped 0.2 -> 1.0 V reading ch0 at codes 0 / 0x8000 / 0xFFFF at every step.
               Leaves both on (CH1 0.9 V, CH2 1.0 V) if everything is consistent, otherwise powers off.
  scan         quick ch0 characterisation (needs both on): coarse sweep, carry DNL, dense carry
               windows, noise -> data/quick_vdd_1p00/, then zeros, CH2 off, CH1 off, summary figure.
  off          pins low, CH2 off, CH1 off

Supplies: CH1 = 0.9 V (level shifter + scan chain), CH2 = DAC VDD (1.0 V for this test, 1.8 V nominal).
The SPD3303X-E has no OVP/OCP and only 10 mA set/readback resolution, so the protection is:
constant-current limit 10 mA on both channels (its smallest non-zero setting), setpoints checked
against hard caps before every turn-on, and a software watchdog that powers off on a voltage
collapse (CC engaged / short / reversed rail), any readable current (>= 10 mA), a voltage above
the cap, or CH2 on with CH1 below 0.85 V.
"""
import os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from FPGA import FPGA
from edes.experiments.devices.base import SiglentSPD3303X_E, Keithley2100

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/home/electron/data/DAC_11062026/'          # all data, figures and logs of the 11/06 cryo test
DATA = ROOT + 'data/'
CORE, DAC = 1, 2                      # SPD3303X-E channels
V_CORE = 0.9
V_CAP = {CORE: 1.0, DAC: 1.0}         # hard caps on setpoint and reading for this test (CH2 at 1.0 V)
I_CC = 0.01                           # A, constant-current limit (10 mA resolution on the -E)
COLLAPSE = 0.05                       # V below setpoint = output in CC -> abort
CORE_MIN = 0.85                       # CH2 only with CH1 at least this high
SCAN_CLK = 1e3
DMM_ADDR = 'USB0::1510::8448::1243106::0::INSTR'     # Keithley 2100
K2701_ADDR = 'TCPIP::192.168.169.104::1394::SOCKET'
DMM = '2701'                          # ch0 is on the Keithley 2701 since 11/06

psu = SiglentSPD3303X_E('TCPIP::192.168.169.101::INSTR')
setpoint = {CORE: 0.0, DAC: 0.0}


def announce(text, fail=False):
    """Spoken "Harry" announcement (~/.claude/announce.sh: beep tune, then speech)."""
    print(f'[announce] {text}')
    subprocess.run([os.path.expanduser('~/.claude/announce.sh')] + (['--fail'] if fail else []) + [text])


def status():
    return int(psu.query('SYST:STAT?'), 16)


def is_on(ch):
    return bool(status() >> (3 + ch) & 1)      # bit 4 = CH1, bit 5 = CH2


def measure(ch):
    v = float(psu.query(f'MEAS:VOLT? CH{ch}'))
    i = float(psu.query(f'MEAS:CURR? CH{ch}'))
    return v, i


def set_voltage(ch, v):
    v = round(float(v), 2)
    assert 0 <= v <= V_CAP[ch], f'CH{ch} setpoint {v} V above the {V_CAP[ch]} V cap'
    if ch == DAC and v > 0:
        assert is_on(CORE) and measure(CORE)[0] >= CORE_MIN, 'CH2 only with CH1 on'
    psu.write(f'CH{ch}:VOLT {v:.2f}')
    time.sleep(0.2)
    back = float(psu.query(f'CH{ch}:VOLT?'))
    assert abs(back - v) < 0.006, f'CH{ch} setpoint reads {back} V, wanted {v} V'
    setpoint[ch] = v


def configure(ch, v):
    """Setpoint and CC limit, output must be off."""
    assert not is_on(ch), f'CH{ch} is on'
    psu.write(f'CH{ch}:CURR {I_CC}')
    time.sleep(0.2)
    assert abs(float(psu.query(f'CH{ch}:CURR?')) - I_CC) < 1e-4
    set_voltage(ch, v)


def attach(configure_fpga=False):
    fpga = FPGA(configure=configure_fpga)
    fpga.board.static(0, 0, 0)
    return fpga


def shutdown(fpga=None):
    if fpga is not None:
        fpga.board.static(0, 0, 0)
    psu.output_off(DAC)
    time.sleep(0.3)
    psu.output_off(CORE)


def abort(msg, fpga=None):
    shutdown(fpga)
    announce(f'DAC test aborted, {msg.split(":")[-1].split(" - ")[0].strip()}', fail=True)
    raise SystemExit(f'ABORT: {msg} - pins low, supplies off')


def check_psu(stage, fpga=None):
    out = {}
    st = status()
    for ch in (CORE, DAC):
        v, i = measure(ch)
        out[ch] = (v, i)
        on = bool(st >> (3 + ch) & 1)
        if v > V_CAP[ch] + 0.02 or i >= I_CC * 0.95:
            abort(f'{stage}: CH{ch} {v:.3f} V {i*1e3:.0f} mA', fpga)
        if on and v < setpoint[ch] - COLLAPSE:
            abort(f'{stage}: CH{ch} collapsed to {v:.3f} V (set {setpoint[ch]:.2f} V) - CC engaged', fpga)
        if on and st >> (ch - 1) & 1:                # bit 0 / 1 = CH1 / CH2 in CC mode
            abort(f'{stage}: CH{ch} in constant-current mode', fpga)
    if out[DAC][0] > 0.3 and out[CORE][0] < CORE_MIN:
        abort(f'{stage}: CH2 at {out[DAC][0]:.3f} V with CH1 at {out[CORE][0]:.3f} V', fpga)
    print(f'{stage:>30s}: CH1 {out[CORE][0]:.3f} V {out[CORE][1]*1e3:3.0f} mA | '
          f'CH2 {out[DAC][0]:.3f} V {out[DAC][1]*1e3:3.0f} mA')
    return out


def turn_on(ch, fpga):
    assert setpoint[ch] <= V_CAP[ch]
    psu.output_on(ch)
    t0 = time.time()
    while measure(ch)[0] < setpoint[ch] - COLLAPSE:
        if time.time() - t0 > 3:
            abort(f'CH{ch} did not reach {setpoint[ch]} V in 3 s', fpga)
        time.sleep(0.2)


def ramp(ch, volts, fpga, dwell=1.0, each=None):
    rows = []
    for v in volts:
        set_voltage(ch, v)
        if not is_on(ch):
            turn_on(ch, fpga)
        time.sleep(1.0)                          # the SPD3303X-E readback lags a setpoint change
        t0 = time.time()
        while time.time() - t0 < dwell:
            time.sleep(0.3)
            out = check_psu(f'CH{ch} {v:.2f} V', fpga)
        rows.append((v, *out[CORE], *out[DAC], *(each() if each else ())))
    return rows


def shift(fpga, bits):
    """Shift 128 bits in (FPGA.send latches them), return the 128 bits that came out."""
    fpga.binary[:] = [int(b) for b in bits]
    fpga.send()
    return np.array([int(c) for c in ''.join(fpga.read())])


def start_shifting(fpga):
    fpga.board.set_en_mode('shift')
    print('scan_clk', fpga.board.set_scan_clk(SCAN_CLK), 'Hz, scan_en mode shift')
    fpga.board.static(None)


class Keithley2701:
    """Keithley 2701 front input over its raw socket (TCPIP .104:1394), same read() as Keithley2100."""
    def __init__(self, addr=K2701_ADDR):
        import pyvisa
        self.instrument = pyvisa.ResourceManager().open_resource(addr, read_termination='\n',
                                                                 write_termination='\n')
        self.instrument.timeout = 20000
        print('>>> Connected to', self.instrument.query('*IDN?').strip())

    def configure_V(self, rng=1):
        w = self.instrument.write
        w('*CLS'); w(':INIT:CONT OFF'); w(':TRIG:COUN 1'); w(':SAMP:COUN 1')
        w(":SENS:FUNC 'VOLT:DC'"); w(f':SENS:VOLT:DC:RANG {rng}'); w(':SENS:VOLT:DC:NPLC 10')
        w(':SENS:VOLT:DC:IDIV OFF')              # >10 GOhm input on the 1 V range (no 10 MOhm divider)
        w(':SENS:VOLT:DC:AVER:STAT OFF')         # default digital filter (moving 10, 0.1 % window) smears steps < 10 mV (11/08)
        w(':FORM:ELEM READ')
        time.sleep(0.5)

    def read(self):
        return float(self.instrument.query('READ?').strip().split(',')[0].rstrip('VDC'))


def open_dmm(rng=1):
    """ch0 on a DMM at fixed range, >10 GOhm input, NPLC 10. DMM = '2701' (from 11/06) or '2100'."""
    if DMM == '2701':
        dmm = Keithley2701()
        dmm.configure_V(rng)
        assert dmm.instrument.query(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF')
        return dmm
    dmm = Keithley2100(DMM_ADDR)
    dmm.configure_V(rng)
    dmm.instrument.write('INP:IMP:AUTO ON')
    dmm.instrument.write('VOLT:DC:NPLC 10')
    dmm.instrument.timeout = 20000
    assert dmm.instrument.query('INP:IMP:AUTO?').strip() == '1'
    return dmm


def chain_test(fpga):
    rng = np.random.default_rng(11)
    zeros = np.zeros(128, int)
    pats = [rng.integers(0, 2, 128), np.array([1, 1, 0, 0] * 32), zeros]
    shift(fpga, zeros)
    prev, errs = zeros, []
    for p in pats:
        back = shift(fpga, p)
        errs.append(int((back != prev).sum()))
        print(f'  sent {"".join(map(str, p[:24]))}..  got back previous with {errs[-1]} bit errors')
        prev = p
    return errs


def step_check():
    assert not is_on(CORE) and not is_on(DAC), 'start with both outputs off'
    assert status() >> 2 & 3 == 1, 'SPD3303X-E not in independent mode'
    configure(CORE, 0.2)
    configure(DAC, 0.0)
    fpga = attach(configure_fpga=True)           # supplies off: safe to (re)load the bitfile
    dmm = open_dmm(1)
    log = {}
    try:
        print('--- 1. CH1 (0.9 V rail) alone, ramped; ch0 should stay ~0')
        log['ch1_ramp'] = np.array(ramp(CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga, each=lambda: (dmm.read(),)))
        for r in log['ch1_ramp']:
            print(f'  CH1 {r[0]:.2f} V -> reads {r[1]:.3f} V, ch0 {r[5]*1e3:8.3f} mV')
        print('--- 2. scan chain at CH1 0.9 V (CH2 off)')
        start_shifting(fpga)
        errs = chain_test(fpga)
        log['chain_errors'] = np.array(errs)
        check_psu('after chain', fpga)
        if any(errs):
            abort(f'scan chain readback errors {errs} with only CH1 on', fpga)
        print('--- 3. CH2 (DAC rail) ramped with CH1 at 0.9 V; ch0 at codes 0 / 0x8000 / 0xFFFF')

        def ch0_codes():
            vals = []
            for W in (0x0000, 0x8000, 0xFFFF):
                fpga.binary[:] = [0] * 128
                fpga.set_code(0, W)
                fpga.send()
                time.sleep(1.0)
                vals.append(np.mean([dmm.read() for _ in range(3)]))
            fpga.binary[:] = [0] * 128
            fpga.send()
            return tuple(vals)

        log['ch2_ramp'] = np.array(ramp(DAC, [0.2, 0.4, 0.6, 0.8, 0.9, 1.0], fpga, each=ch0_codes))
        for r in log['ch2_ramp']:
            print(f'  CH2 {r[0]:.2f} V (reads {r[3]:.3f} V): ch0 0x0000 {r[5]*1e3:8.3f} mV, '
                  f'0x8000 {r[6]*1e3:8.3f} mV, 0xFFFF {r[7]*1e3:8.3f} mV   '
                  f'(FS / VDD = {r[7]/r[3]:.3f}, mid / FS = {r[6]/r[7]:.3f})')
        fpga.board.static(0, 0, 0)
    except BaseException:
        shutdown(fpga)
        raise
    finally:
        np.savez(DATA + 'connection_check.npz', **log)
    last = log['ch2_ramp'][-1]
    ok = abs(last[7] / last[3] - 1) < 0.1 and abs(last[6] / last[7] - 0.5) < 0.05 and abs(last[5]) < 0.01
    if not ok:
        abort('ch0 does not follow the CH2 rail at 1.0 V', fpga)
    print('CONNECTIONS OK: chain runs on CH1 alone, ch0 full scale follows CH2. Left on: CH1 0.9 V, CH2 1.0 V')


def step_scan():
    from quick_scan import run_quick
    assert is_on(CORE) and is_on(DAC), 'run the check step first (both supplies on)'
    setpoint[CORE] = float(psu.query(f'CH{CORE}:VOLT?'))
    setpoint[DAC] = float(psu.query(f'CH{DAC}:VOLT?'))
    assert setpoint[CORE] == V_CORE and setpoint[DAC] <= V_CAP[DAC], setpoint
    out = DATA + f'quick_vdd_{setpoint[DAC]:.2f}'.replace('.', 'p')
    os.makedirs(out + '/data', exist_ok=True)
    os.makedirs(out + '/figures', exist_ok=True)
    fpga = attach()
    dmm = open_dmm(1)
    start_shifting(fpga)
    try:
        run_quick(fpga, dmm, out)
    except BaseException as e:
        shutdown(fpga)
        announce(f'DAC quick scan aborted, {type(e).__name__}', fail=True)
        raise
    try:
        fpga.binary[:] = [0] * 128
        fpga.send()
    finally:
        shutdown(fpga)
        check_psu('powered down')
    subprocess.run([sys.executable, os.path.join(HERE, '..', 'testing_10292026', 'ch0_summary_plot.py'), out],
                   check=True, cwd=os.path.join(HERE, '..', 'testing_10292026'),
                   env={**os.environ, 'MPLBACKEND': 'Agg'})
    announce('DAC quick scan succeeded')


def step_off():
    fpga = attach()
    shutdown(fpga)
    check_psu('off')


if __name__ == '__main__':
    os.makedirs(DATA, exist_ok=True)
    step, *args = sys.argv[1:]
    {'check': step_check, 'scan': step_scan, 'off': step_off}[step](*args)
