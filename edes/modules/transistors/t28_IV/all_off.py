"""Emergency all-off for the T28 transistor IV bench.   python all_off.py [--polarity pmos|nmos] [--dry-run]

Use it to bring the bench to a safe state remotely (e.g. on a Slack request). Steps:
  1. Running IV scripts (pmos_iv.py, iv_meas.py, jump_test.py, probe_step.py, m8_gate_diag.py) get SIGINT, so they
     run their own safe shutdown; wait up to --wait s for them to exit (SIGTERM after that).
  2. Power down with the supplies' own readback (no meters needed), same order as pmos_iv.py:
       pMOS: gate high (VDD09 + 10 mV) -> drain 0 + off -> VDD18 ramp down + off -> VDD09 ramp down with the gate
             following -> gate 0 + off (rigol wiring: 50 mV steps, gate lowered FIRST each step so it never
             leads VDD09: gate-pad ESD diode to VDD09, user 12/03/2026)
       nMOS: drain 0 + off -> gate 0 + off -> VDD18 ramp down + off -> VDD09 ramp down + off
  3. Read back every output state and print it.

Wiring (--wiring, default rigol = pmos_iv.py --wiring rigol, 12/01/2026): Rigol DP822A CH1 = drain, Rigol CH2 = VDD09,
Siglent CH2 = gate, no VDD18; Siglent CH1 powers something else and is NEVER touched.
--wiring siglent (11/05/2026): Siglent CH1 = VDD09, Siglent CH2 = gate, Rigol CH1 = drain, Rigol CH2 = VDD18.
Default = taken from a running pmos_iv.py command line (--wiring), otherwise rigol.
--polarity: default = taken from a running pmos_iv.py command line (--polarity), otherwise pMOS order.
--dry-run: list the processes and the steps, open no instrument, send nothing.
Does not touch the cooldown tracker (S11 / temperatures) or any other experiment.
"""
import argparse, os, re, signal, subprocess, sys, time
from datetime import datetime

SIGLENT = 'TCPIP::192.168.169.235::INSTR'      # DHCP: was .101 until 11/2026
RIGOL = 'USB0::6833::3601::DP8L251900013::0::INSTR'
VDD09_CH, GATE_CH = 1, 2          # Siglent
DRAIN_CH, VDD18_CH = 1, 2         # Rigol
IV_SCRIPTS = ('pmos_iv.py', 'iv_meas.py', 'jump_test.py', 'probe_step.py', 'm8_gate_diag.py')


def log(m):
    print(f'{datetime.now():%H:%M:%S} {m}', flush=True)


def iv_processes():
    """[(pid, cmdline)] of running IV bench scripts (not this one)"""
    out = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout
    procs = []
    for line in out.splitlines():
        pid, _, args = line.strip().partition(' ')
        tok = args.split()
        if (int(pid) != os.getpid() and tok and os.path.basename(tok[0]).startswith('python')
                and any(os.path.basename(x) in IV_SCRIPTS for x in tok[1:4])):   # python [-u] script.py ...
            procs.append((int(pid), args))
    return procs


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_processes(procs, wait, dry):
    for pid, args in procs:
        log(f'{"would send" if dry else "sending"} SIGINT to {pid}: {args}')
        if not dry:
            os.kill(pid, signal.SIGINT)
    if dry or not procs:
        return
    t0 = time.time()
    while any(alive(p) for p, _ in procs) and time.time() - t0 < wait:
        time.sleep(1)
    for pid, _ in procs:
        if alive(pid):
            log(f'{pid} still running after {wait:.0f} s: SIGTERM')
            os.kill(pid, signal.SIGTERM)
            time.sleep(3)
        log(f'{pid} {"STILL RUNNING" if alive(pid) else "exited"}')


def ramp_values(v):
    """v, v-0.1, ... down to just above 0 (2 decimals)"""
    xs, x = [], round(v - 0.1, 2)
    while x > 0.05:
        xs.append(x)
        x = round(x - 0.1, 2)
    return xs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--polarity', choices=('pmos', 'nmos'), default=None)
    ap.add_argument('--wiring', choices=('rigol', 'siglent'), default=None)
    ap.add_argument('--wait', type=float, default=90.0, help='s to wait for running IV scripts to shut down')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    dry = a.dry_run

    procs = iv_processes()
    log(f'running IV scripts: {len(procs)}' + ''.join(f'\n    {p} {c}' for p, c in procs))
    pol = a.polarity
    if pol is None:
        m = [re.search(r'--polarity\s+(\w+)', c) for _, c in procs]
        pol = next((x.group(1) for x in m if x), 'pmos')
    log(f'polarity: {pol}' + ('' if a.polarity else ' (auto)'))
    wiring = a.wiring
    if wiring is None:
        m = [re.search(r'--wiring\s+(\w+)', c) for _, c in procs]
        wiring = next((x.group(1) for x in m if x), 'rigol')
    log(f'wiring: {wiring}' + ('' if a.wiring else ' (auto)'))
    rigol = wiring == 'rigol'
    stop_processes(procs, a.wait, dry)

    steps_p = ['gate high (VDD09 + 10 mV)', 'drain 0', 'drain off', 'VDD18 ramp down + off',
               'VDD09 ramp down, gate following', 'gate 0', 'gate off']
    steps_n = ['drain 0', 'drain off', 'gate 0', 'gate off', 'VDD18 ramp down + off', 'VDD09 ramp down + off']
    if rigol:
        steps_p = ['gate high (VDD09 + 10 mV)', 'drain 0', 'drain off', 'VDD09 (Rigol CH2) ramp down, gate following',
                   'gate 0', 'gate off']
        steps_n = ['drain 0', 'drain off', 'gate 0', 'gate off', 'VDD09 (Rigol CH2) ramp down + off']
    if dry:
        log('dry run, no instrument opened. Steps: ' + ' -> '.join(steps_p if pol == 'pmos' else steps_n))
        return

    import pyvisa as visa
    rm = visa.ResourceManager()
    sig = rm.open_resource(SIGLENT); sig.timeout = 5000
    rig = rm.open_resource(RIGOL); rig.timeout = 5000
    errors = []

    def t(f, what):
        try:
            f(); log(f'  {what}')
        except Exception as e:
            errors.append(what); log(f'  FAILED {what}: {e}')

    def drain_down():
        t(lambda: rig.write(f':SOUR{DRAIN_CH}:VOLT 0.000'), 'drain setpoint 0 V')
        t0 = time.time()
        while time.time() - t0 < 10:
            try:
                if float(rig.query(f':MEAS:VOLT? CH{DRAIN_CH}')) < 0.05:
                    break
            except Exception:
                break
            time.sleep(0.3)
        t(lambda: rig.write(f':OUTP CH{DRAIN_CH},OFF'), 'drain (Rigol CH1) off')

    def vdd18_down():
        def f():
            if rig.query(f':OUTP? CH{VDD18_CH}').strip() == 'ON':
                for x in ramp_values(float(rig.query(f':SOUR{VDD18_CH}:VOLT?'))):
                    rig.write(f':SOUR{VDD18_CH}:VOLT {x:.3f}'); time.sleep(0.3)
            rig.write(f':OUTP CH{VDD18_CH},OFF')
        t(f, 'VDD18 (Rigol CH2) ramped down + off')

    def vdd09_down(gate_follows):
        def f():
            for x in ramp_values(float(sig.query(f'CH{VDD09_CH}:VOLT?'))):
                sig.write(f'CH{VDD09_CH}:VOLT {x:.2f}'); time.sleep(0.4)
                if gate_follows:
                    sig.write(f'CH{GATE_CH}:VOLT {min(x + 0.01, 0.92):.2f}')
            sig.write(f'CH{VDD09_CH}:VOLT 0.00'); time.sleep(0.4)
            sig.write(f'OUTP CH{VDD09_CH},OFF')
        t(f, 'VDD09 (Siglent CH1) ramped down + off' + (', gate following' if gate_follows else ''))

    def gate_down():
        t(lambda: sig.write(f'CH{GATE_CH}:VOLT 0.00'), 'gate 0 V'); time.sleep(0.3)
        t(lambda: sig.write(f'OUTP CH{GATE_CH},OFF'), 'gate (Siglent CH2) off')

    def vdd09r_down(gate_follows):
        def f():
            if rig.query(f':OUTP? CH{VDD18_CH}').strip() == 'ON':
                sp = float(rig.query(f':SOUR{VDD18_CH}:VOLT?'))
                off = max(float(rig.query(f':MEAS:VOLT? CH{VDD18_CH}')) - sp, 0.0) if sp > 0.05 else 0.0
                # 50 mV steps, GATE FIRST (user 12/03/2026: gate-pad ESD diode to VDD09 conducts at V_G - VDD09
                # ~0.7 V): lower the gate to the next VDD09 level, wait for it to fall (no sink), then VDD09
                for x in [round(sp - 0.05 * k, 3) for k in range(1, int(sp / 0.05) + 1) if sp - 0.05 * k > 0.02] + [0.0]:
                    if gate_follows:
                        lvl = x + off if x > 0 else 0.0
                        sig.write(f'CH{GATE_CH}:VOLT {min(round(lvl + 0.01, 2), 0.92):.2f}')
                        t0 = time.time()
                        while time.time() - t0 < 15:
                            try:
                                if float(sig.query(f'MEAS:VOLT? CH{GATE_CH}')) <= lvl + 0.03:
                                    break
                            except Exception:
                                break
                            time.sleep(0.2)
                    rig.write(f':SOUR{VDD18_CH}:VOLT {x:.3f}'); time.sleep(0.4)
                time.sleep(0.4)
            rig.write(f':OUTP CH{VDD18_CH},OFF')
        t(f, 'VDD09 (Rigol CH2) ramped down + off' + (', gate following' if gate_follows else ''))

    log('powering down')
    if rigol and pol == 'pmos':
        try:
            vdd = float(rig.query(f':MEAS:VOLT? CH{VDD18_CH}')) if rig.query(f':OUTP? CH{VDD18_CH}').strip() == 'ON' else 0.0
        except Exception:
            vdd = 0.9
        t(lambda: sig.write(f'CH{GATE_CH}:VOLT {min(round(vdd + 0.01, 2), 0.92):.2f}'), 'gate high (pMOS off)')
        time.sleep(1.0)
        drain_down(); vdd09r_down(gate_follows=True); gate_down()
    elif rigol:
        drain_down(); gate_down(); vdd09r_down(gate_follows=False)
    elif pol == 'pmos':
        try:
            vdd = float(sig.query(f'CH{VDD09_CH}:VOLT?'))
        except Exception:
            vdd = 0.0
        t(lambda: sig.write(f'CH{GATE_CH}:VOLT {min(round(vdd + 0.01, 2), 0.92):.2f}'), 'gate high (pMOS off)')
        time.sleep(1.0)
        drain_down(); vdd18_down(); vdd09_down(gate_follows=True); gate_down()
    else:
        drain_down(); gate_down(); vdd18_down(); vdd09_down(gate_follows=False)

    state = {}
    for name, q in ((f'Rigol CH{DRAIN_CH} (drain)', lambda: rig.query(f':OUTP? CH{DRAIN_CH}')),
                    (f'Rigol CH{VDD18_CH} ({"VDD09" if rigol else "VDD18"})', lambda: rig.query(f':OUTP? CH{VDD18_CH}'))):
        try:
            state[name] = q().strip()
        except Exception as e:
            state[name] = f'? ({e})'
    try:
        st = int(sig.query('SYST:STAT?').strip(), 16)        # Siglent: bit 4 = CH1 on, bit 5 = CH2 on
        if not rigol:                                         # rigol wiring: CH1 is not ours
            state['Siglent CH1 (VDD09)'] = 'ON' if st & 0x10 else 'OFF'
        state['Siglent CH2 (gate)'] = 'ON' if st & 0x20 else 'OFF'
    except Exception as e:
        state['Siglent'] = f'? ({e})'
    log('output states: ' + ', '.join(f'{k} {v}' for k, v in state.items()))
    ok = not errors and all(v == 'OFF' for v in state.values())
    log('ALL OFF' if ok else f'NOT CONFIRMED: failed steps {errors}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
