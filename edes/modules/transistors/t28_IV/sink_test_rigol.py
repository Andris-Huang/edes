"""Can Rigol DP822A CH1 sink the pMOS drain current?   (one-off, 11/05/2026)

Wiring for this test (user swapped the CH1s):
  Rigol CH1   -> pMOS drain (through the Keithley 2100 ammeter; Agilent on the drain)
  Siglent CH1 -> VDD09 = pMOS source AND body (n-well)
  Siglent CH2 -> gate (Keithley 2701)        Rigol CH2 -> VDD18 (held at 0.6 V, diode-like load)

Rules: gate >= VDD09 whenever the device should be off (power-up / power-down), drain always <= VDD09
(drain-body and drain-ESD diodes to VDD09 never forward-biased), every node <= 0.9 V.
Test: VDD09 0.90 V, drain 0.80 V; gate stepped down (pMOS on), then the drain stepped down (V_SD up).
"Held" = Agilent drain within |I|*30 ohm + 30 mV of the Rigol setpoint; the first not-held point ends the test.
"""
import os, sys, time, json, subprocess
from datetime import datetime
import numpy as np
import pyvisa as visa

OUT = '/home/electron/data/xtor_IV_RT_11052026'
V_MAX = 0.90
I_ABORT = 0.010
LOG = []


def log(m):
    line = f'{datetime.now():%H:%M:%S} {m}'
    print(line, flush=True); LOG.append(line)


def fnum(s):
    s = s.strip().split(',')[0]
    while s and s[-1].isalpha():
        s = s[:-1]
    return float(s)


rm = visa.ResourceManager()
sig = rm.open_resource('TCPIP::192.168.169.101::INSTR'); sig.timeout = 5000
rig = rm.open_resource('USB0::6833::3601::DP8L251900013::0::INSTR'); rig.timeout = 5000
ag = rm.open_resource('USB0::2391::7175::MY53200916::0::INSTR'); ag.timeout = 10000
ki = rm.open_resource('USB0::1510::8448::1243106::0::INSTR'); ki.timeout = 10000
kg = rm.open_resource('TCPIP::192.168.169.107::1394::SOCKET', read_termination='\n', write_termination='\n')
kg.timeout = 10000
VDD09_CH, GATE_CH = 1, 2          # Siglent
DRAIN_CH, VDD18_CH = 1, 2         # Rigol


class Abort(Exception):
    pass


def meters_setup():
    ag.write('CONF:VOLT:DC 10'); ag.write('VOLT:DC:NPLC 1')
    ag.write('VOLT:DC:IMP:AUTO ON')   # >10 GOhm input on the 10 V range (default 10 MOhm), 11/08
    assert ag.query('VOLT:DC:IMP:AUTO?').strip() == '1', 'Agilent not in >10 GOhm mode'
    ki.write('CONF:CURR:DC 0.1'); ki.write('CURR:DC:NPLC 1'); ki.write('SAMP:COUN 1')
    kg.write(':INIT:CONT OFF'); kg.write(':TRIG:COUN 1'); kg.write(':SAMP:COUN 1')
    kg.write(":SENS:FUNC 'VOLT:DC'"); kg.write(':SENS:VOLT:DC:RANG 10'); kg.write(':SENS:VOLT:DC:NPLC 1')
    kg.write(':FORM:ELEM READ')
    kg.write(':SENS:VOLT:DC:IDIV OFF'); kg.write(':SENS:VOLT:DC:AVER:STAT OFF')   # >10 GOhm input (no 10 MOhm divider); default filter (moving 10, 0.1 % window) smears small steps (11/08)
    time.sleep(0.3)
    assert kg.query(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF') and kg.query(':SENS:VOLT:DC:AVER:STAT?').strip() in ('0', 'OFF'), '2701 not in >10 GOhm / filter-off mode'
    time.sleep(0.5)


vd = lambda: fnum(ag.query('READ?'))
vg = lambda: fnum(kg.query('READ?'))
iraw = lambda: fnum(ki.query('READ?'))


def s_set(ch, v, cap=V_MAX):
    v = round(min(max(float(v), 0.0), cap), 2)
    sig.write(f'CH{ch}:VOLT {v:.2f}')
    back = float(sig.query(f'CH{ch}:VOLT?'))
    if abs(back - v) > 0.006:
        raise Abort(f'Siglent CH{ch} reads {back}, sent {v:.2f}')
    return v


def r_set(ch, v, cap):
    v = round(min(max(float(v), 0.0), cap), 3)
    rig.write(f':SOUR{ch}:VOLT {v:.3f}')
    back = float(rig.query(f':SOUR{ch}:VOLT?'))
    if abs(back - v) > 0.0015:
        raise Abort(f'Rigol CH{ch} reads {back}, sent {v:.3f}')
    return v


def r_meas(ch):
    return float(rig.query(f':MEAS:VOLT? CH{ch}')), float(rig.query(f':MEAS:CURR? CH{ch}'))


def r_arm(ch, cc, ovp, ocp):
    rig.write(f':SOUR{ch}:CURR {cc:.4f}')
    rig.write(f':OUTP:OVP:VAL CH{ch},{ovp:.3f}'); rig.write(f':OUTP:OVP CH{ch},ON')
    rig.write(f':OUTP:OCP:VAL CH{ch},{ocp:.4f}'); rig.write(f':OUTP:OCP CH{ch},ON')
    rig.write(f':OUTP:OCP:CLEAR CH{ch}'); rig.write(f':OUTP:OVP:CLEAR CH{ch}')
    time.sleep(0.2)
    got = (float(rig.query(f':SOUR{ch}:CURR?')), float(rig.query(f':OUTP:OVP:VAL? CH{ch}')),
           float(rig.query(f':OUTP:OCP:VAL? CH{ch}')))
    if abs(got[0] - cc) > 1e-4 or abs(got[1] - ovp) > 1e-3 or abs(got[2] - ocp) > 1e-4 or \
       rig.query(f':OUTP:OVP? CH{ch}').strip() != 'ON' or rig.query(f':OUTP:OCP? CH{ch}').strip() != 'ON':
        raise Abort(f'Rigol CH{ch} protection not armed: {got}')
    log(f'Rigol CH{ch}: CC {cc*1e3:.0f} mA, OVP {ovp:.2f} V, OCP {ocp*1e3:.0f} mA')


def settle(meter, t_min=0.9, dv=0.001, timeout=10):
    time.sleep(t_min); prev = meter(); t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.2); v = meter()
        if abs(v - prev) < dv:
            return v
        prev = v
    return v


def wait_for(meter, target, tol, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = meter()
        if abs(v - target) < tol:
            return v
        time.sleep(0.1)
    return v


def guard(where, vdd09_set):
    i = iraw(); d = vd()
    if abs(i) > I_ABORT:
        raise Abort(f'{where}: |I| {i*1e3:.2f} mA')
    if d > V_MAX + 0.02 or d > vdd09_set + 0.05:
        raise Abort(f'{where}: drain {d:.3f} V above VDD09 {vdd09_set:.2f} V / limit')
    for ch in (1, 2):
        if rig.query(f':OUTP:OCP:QUES? CH{ch}').strip() == 'YES' or rig.query(f':OUTP:OVP:QUES? CH{ch}').strip() == 'YES':
            raise Abort(f'{where}: Rigol CH{ch} protection tripped')
    return d, i


def shutdown():
    """gate high (off) -> drain 0 + off once discharged -> VDD18 off -> VDD09 down with gate >= it -> gate off"""
    def t(f, w):
        try:
            f()
        except Exception as e:
            log(f'off ({w}): {e}')
    t(lambda: sig.write(f'CH{GATE_CH}:VOLT 0.90'), 'gate high'); time.sleep(1.0)
    t(lambda: rig.write(f':SOUR{DRAIN_CH}:VOLT 0.000'), 'drain 0')
    try:
        d = wait_for(vd, 0.0, 0.05, 15); log(f'  drain discharged to {d*1e3:.0f} mV')
    except Exception as e:
        log(f'off (drain wait): {e}')
    t(lambda: rig.write(f':OUTP CH{DRAIN_CH},OFF'), 'drain off')
    try:
        if rig.query(f':OUTP? CH{VDD18_CH}').strip() == 'ON':
            v = float(rig.query(f':SOUR{VDD18_CH}:VOLT?'))
            for x in np.round(np.arange(v, 0.05, -0.1), 3)[1:]:
                rig.write(f':SOUR{VDD18_CH}:VOLT {x:.3f}'); time.sleep(0.3)
        rig.write(f':OUTP CH{VDD18_CH},OFF')
    except Exception as e:
        log(f'off (VDD18): {e}')
    try:
        v = float(sig.query(f'CH{VDD09_CH}:VOLT?'))
        for x in np.round(np.arange(v, 0.05, -0.1), 2)[1:]:
            t0 = time.time()
            while vd() > x + 0.3 and time.time() - t0 < 10:
                time.sleep(0.2)
            sig.write(f'CH{VDD09_CH}:VOLT {x:.2f}'); time.sleep(0.4)
            sig.write(f'CH{GATE_CH}:VOLT {min(x + 0.01, V_MAX):.2f}')
        sig.write(f'CH{VDD09_CH}:VOLT 0.00'); time.sleep(0.5)
        sig.write(f'OUTP CH{VDD09_CH},OFF')
    except Exception as e:
        log(f'off (VDD09): {e}')
    t(lambda: sig.write(f'CH{GATE_CH}:VOLT 0.00'), 'gate 0')
    t(lambda: sig.write(f'OUTP CH{GATE_CH},OFF'), 'gate off')
    log('all off: gate high, drain (Rigol CH1) off, VDD18 off, VDD09 (Siglent CH1) down with gate following, gate off')


def main():
    st = int(sig.query('SYST:STAT?'), 16)
    if st >> 4 & 1 or st >> 5 & 1 or (st >> 2) & 3 != 1:
        raise SystemExit(f'Siglent outputs on or not independent (STAT {st:#x}) - not starting')
    if any(rig.query(f':OUTP? CH{c}').strip() == 'ON' for c in (1, 2)):
        raise SystemExit('Rigol output on - not starting')
    meters_setup()
    log(f'baseline: drain {vd()*1e3:.1f} mV, gate {vg()*1e3:.1f} mV, I {iraw()*1e6:.2f} uA')
    # configure with outputs off
    r_set(DRAIN_CH, 0.0, V_MAX); r_arm(DRAIN_CH, cc=0.010, ovp=1.0, ocp=0.015)
    r_set(VDD18_CH, 0.1, 0.6); r_arm(VDD18_CH, cc=0.005, ovp=0.8, ocp=0.010)
    s_set(GATE_CH, 0.0); s_set(VDD09_CH, 0.0)
    sig.write(f'CH{GATE_CH}:CURR 0.01'); sig.write(f'CH{VDD09_CH}:CURR 0.02')
    rows = []
    try:
        # 1. gate on at 0, VDD09 up with the gate raised first at each step
        sig.write(f'OUTP CH{GATE_CH},ON'); time.sleep(0.3)
        sig.write(f'OUTP CH{VDD09_CH},ON'); time.sleep(0.3)
        for v in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            s_set(GATE_CH, min(v + 0.01, V_MAX)); g = settle(vg, 0.6)
            if g < v - 0.02:
                raise Abort(f'gate {g:.3f} V did not follow to {v + 0.01:.2f} V')
            s_set(VDD09_CH, v); time.sleep(0.8)
            d = vd()
            log(f'  VDD09 {v:.2f} V: gate {g:.3f} V, drain (floating) {d*1e3:.1f} mV, I {iraw()*1e6:.2f} uA')
            if d > 0.3:
                raise Abort(f'drain follows VDD09 ({d:.3f} V) - pMOS on or wiring not as expected')
        # VDD18 to 0.6 V at the terminals (setpoint 0.553 V, 47 mV readback offset)
        rig.write(f':OUTP CH{VDD18_CH},ON')
        for v in np.round(np.arange(0.1, 0.553, 0.05), 3).tolist() + [0.553]:
            r_set(VDD18_CH, v, 0.6); time.sleep(0.4)
        time.sleep(0.5)
        log(f'VDD18 up: Rigol CH2 readback {r_meas(VDD18_CH)}')
        # 2. swap check: Rigol CH1 at 0.10 V must appear on the drain
        rig.write(f':OUTP CH{DRAIN_CH},ON'); time.sleep(0.3)
        r_set(DRAIN_CH, 0.10, V_MAX); d = settle(vd, 0.8); g = vg(); i = iraw()
        log(f'Rigol CH1 0.10 V: drain {d:.4f} V, gate {g:.3f} V, I {i*1e6:.2f} uA')
        if abs(d - 0.10) > 0.03:
            raise Abort(f'drain {d:.3f} V does not follow Rigol CH1 (0.10 V) - swap not as expected')
        # 3. drain 0.80 V (V_SD 0.1), pMOS still off
        for v in (0.3, 0.5, 0.7, 0.8):
            r_set(DRAIN_CH, v, V_MAX); d = settle(vd, 0.6)
        d, i = guard('drain 0.8, off', 0.9)
        log(f'drain 0.80 V, gate 0.91 V (off): drain {d:.4f} V, I {i*1e6:.2f} uA')
        isign = None

        def point(tag, vset, gate_set):
            d = settle(vd, 0.9); d, i = guard(tag, 0.9); g = vg()
            rv, ri = r_meas(DRAIN_CH)
            held = abs(d - vset) < abs(i) * 30 + 0.03
            rows.append((gate_set, g, vset, d, i, rv, ri, held))
            log(f'  {tag}: gate {g:.3f} V, Rigol set {vset:.3f} / readback {rv:.3f} V {ri*1e3:+.2f} mA, '
                f'drain {d:.4f} V, I {i*1e3:+.3f} mA -> {"HELD" if held else "NOT held (drain floats)"}')
            return held, i

        # 4. turn the pMOS on at V_SD = 0.1 V
        for gset in (0.60, 0.40, 0.20, 0.00):
            s_set(GATE_CH, gset)
            wait_for(vg, gset, 0.01, 30)
            held, i = point(f'V_SG~{0.9 - gset:.1f}, V_SD 0.1', 0.80, gset)
            if not held:
                raise StopIteration
        # 5. gate 0: increase V_SD (lower the drain)
        for vset in (0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10):
            r_set(DRAIN_CH, vset, V_MAX)
            held, i = point(f'V_SG 0.9, V_SD ~{0.9 - vset:.1f}', vset, 0.0)
            if not held:
                raise StopIteration
        log('Rigol CH1 held the drain at every point')
    except StopIteration:
        log('first not-held point reached, stopping')
    except (Abort, Exception, KeyboardInterrupt) as e:
        log(f'ABORT: {type(e).__name__}: {e}')
        shutdown()
        subprocess.run([os.path.expanduser('~/.claude/announce.sh'), '--fail', f'sink test aborted, {str(e)[:50]}'])
        raise
    finally:
        if rows:
            np.save(f'{OUT}/sink_test_rigol.npy', np.array(rows, dtype=float))
        with open(f'{OUT}/log_sink_test_rigol_{datetime.now():%H%M%S}.txt', 'w') as f:
            f.write('\n'.join(LOG) + '\n')
    shutdown()
    held = [r for r in rows if r[7]]
    imax = max((abs(r[4]) for r in held), default=0)
    log(f'RESULT: Rigol CH1 held the drain up to |I| = {imax*1e3:.2f} mA '
        f'({sum(1 for r in rows if r[7])}/{len(rows)} points held)')
    with open(f'{OUT}/log_sink_test_rigol_{datetime.now():%H%M%S}.txt', 'w') as f:
        f.write('\n'.join(LOG) + '\n')
    subprocess.run([os.path.expanduser('~/.claude/announce.sh'), 'sink test succeeded'])


if __name__ == '__main__':
    main()
