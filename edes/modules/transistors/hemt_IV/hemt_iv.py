"""Room-temperature DC IV of a HEMT (depletion mode, negative gate), 2026-12-04.

    python hemt_iv.py check                      # instrument IDs + Rigol CH1 state; changes NOTHING
    python hemt_iv.py plan [--preset ...]        # print the sweep that would run; sends nothing
    python hemt_iv.py gate -1.0                  # set the gate only (Zotino ch 31)
    python hemt_iv.py transfer|output|run        # sweeps (run = transfer then output); data + plot to --out
    python hemt_iv.py off                        # drain 0 V + output off, then gate to 0 V

Wiring (user 2026-12-04):
  Rigol DP822A CH1  -> drain (through the Keithley 2100 ammeter if --imeter k2100; Agilent on the drain if --vd agilent)
  Zotino ch 30 (0-indexed = second to last; raw, +-10 V, no amplifier) -> gate (Keithley 2701 on the gate if --vg k2701; else the setpoint is used)
  source -> ground (Zotino ground = crate ground: Rigol CH1 (-) must share it)
  Rigol CH2 is never touched (it was VDD09 of the T28 bench).

Device reference: Fujitsu/Sumitomo FHX13LG (D'Urso thesis 2003, ch. 4.2.1; datasheet):
  abs max V_DS 3.5 V, V_GS -3.0 V, P_tot 180 mW, T_ch 175 C; I_DSS 10/30/60 mA (min/typ/max, V_DS 2 V);
  V_p -0.1/-0.7/-1.5 V (I_DS 1 mA); gm 50 mS typ at 10 mA. D'Urso 300 K: I_D < 1 mA for V_G -0.8..-0.4 V at
  V_D 0.2-1.0 V (pinch-off ~ -0.8 V on his part).
Safety: gate goes to the pinch-off value (--vg-off) BEFORE the drain comes up and the drain goes to 0 BEFORE the
gate comes back to 0 V. A point with I_D > --iabort or I_D*V_D > --pmax ends that row (rest of the row skipped,
drain back to 0). Rigol CH1 CC/OCP/OVP armed before the output turns on.
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
import numpy as np

ARTIQ_DIR = '/home/electron/artiq/experiment/artiq-master'
ARTIQ_RUN = '/home/electron/miniconda3/envs/artiq/bin/artiq_run'
EXP = 'repository/one_time_tests/zotino_set_hemt_gate.py'
RIGOL_ADDR = 'USB0::6833::3601::DP8L251900013::0::INSTR'       # DP822A
AGILENT_ADDR = 'USB0::2391::7175::MY53200916::0::INSTR'
K2100_ADDR = 'USB0::1510::8448::1243106::0::INSTR'
K2701_ADDR = 'TCPIP::192.168.169.211::1394::SOCKET'              # DHCP: was .104 / .107
DRAIN_CH = 1

VG_MIN, VG_MAX = -2.0, 0.0        # software gate limits (V); the ARTIQ experiment allows [-2.5, 0.2]
VD_CAP = 2.0                      # drain setpoint cap (V); abs max 3.5 V, datasheet bias 2 V
PRESETS = {
    # transfer: I_D vs V_G at fixed V_D;  output: I_D vs V_D at fixed V_G
    'quick': dict(tr_vg=np.round(np.arange(-1.5, 0.0001, 0.1), 4), tr_vd=[0.5, 1.0],
                  out_vg=np.round(np.arange(-1.0, 0.0001, 0.2), 4), out_vd=np.round(np.arange(0, 1.5001, 0.1), 4)),
    'fine':  dict(tr_vg=np.round(np.arange(-1.5, 0.0001, 0.02), 4), tr_vd=[0.2, 0.4, 0.6, 0.8, 1.0, 1.5],
                  out_vg=np.round(np.arange(-1.0, 0.0001, 0.1), 4), out_vd=np.round(np.arange(0, 1.5001, 0.05), 4)),
    # D'Urso thesis Figs. 4.2 / 4.3 (300 K) ranges (user 12/04/2026)
    'durso': dict(tr_vg=np.round(np.arange(-0.8, -0.2999, 0.01), 4), tr_vd=[0.2, 0.4, 0.6, 0.8, 1.0],
                  out_vg=np.array([-0.58, -0.52, -0.46, -0.40, -0.34]), out_vd=np.round(np.arange(0, 1.0001, 0.02), 4)),
}
for _p in PRESETS.values():
    for _k in ('tr_vg', 'out_vg', 'out_vd'):
        _p[_k] = np.round(_p[_k], 4) + 0.0     # no -0.0
OUT_DEFAULT = f'/home/electron/data/HEMT_IV_RT_{datetime.now():%m%d%Y}'
LOG = []


def log(m):
    line = f'{datetime.now():%H:%M:%S} {m}'
    print(line, flush=True); LOG.append(line)


def announce(text, fail=False):
    try:
        subprocess.run([os.path.expanduser('~/.claude/announce.sh')] + (['--fail'] if fail else []) + [text], timeout=60)
    except Exception as e:
        log(f'announce failed: {e}')


def fnum(s):
    s = s.strip().split(',')[0]
    while s and s[-1].isalpha():
        s = s[:-1]
    return float(s)


class Abort(Exception):
    pass


class Gate:
    """Zotino raw channel via one artiq_run per setpoint (~0.5 s, kernel cached)"""
    def __init__(self, channel=30, cal=True):
        """cal: apply zotino_ch<N>_cal.json (V_out = gain * V_set + offset, from zotino_cal.py) if it exists"""
        self.channel, self.v = channel, None
        self.gain, self.offset = 1.0, 0.0
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'zotino_ch{channel}_cal.json')
        if cal and os.path.exists(f):
            c = json.load(open(f)); self.gain, self.offset = c['gain'], c['offset']

    def set(self, v):
        """gate output to v (V, calibrated); self.v = the calibrated value"""
        v = round(float(v), 4)
        if not VG_MIN <= v <= VG_MAX:
            raise ValueError(f'gate {v} V outside [{VG_MIN}, {VG_MAX}] V')
        vset = round((v - self.offset) / self.gain, 5)
        r = subprocess.run([ARTIQ_RUN, '--device-db', 'device_db.py', EXP, f'channel={self.channel}', f'voltage={vset}'],
                           cwd=ARTIQ_DIR, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            err = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode
            raise RuntimeError(f'artiq_run failed: {err}')
        self.v = v
        return v


class Bench:
    def __init__(self, a):
        import pyvisa as visa
        self.a, self.rm = a, visa.ResourceManager()
        self.rig = self.rm.open_resource(RIGOL_ADDR); self.rig.timeout = 5000
        self.ki = self.ag = self.kg = None
        if a.imeter == 'k2100':
            self.ki = self.rm.open_resource(K2100_ADDR); self.ki.timeout = 10000
        if a.vd == 'agilent':
            self.ag = self.rm.open_resource(AGILENT_ADDR); self.ag.timeout = 10000
        if a.vg == 'k2701':
            self.kg = self.rm.open_resource(K2701_ADDR, read_termination='\n', write_termination='\n'); self.kg.timeout = 10000
        self.gate = Gate(a.channel)

    # ---- read-only
    def status(self):
        q = self.rig.query
        log(f'Rigol: {q("*IDN?").strip()}')
        for ch in (1, 2):
            log(f'  CH{ch}: output {q(f":OUTP? CH{ch}").strip()}, set {float(q(f":SOUR{ch}:VOLT?")):.3f} V / '
                f'{float(q(f":SOUR{ch}:CURR?"))*1e3:.1f} mA, readback {float(q(f":MEAS:VOLT? CH{ch}")):.4f} V / '
                f'{float(q(f":MEAS:CURR? CH{ch}"))*1e3:.2f} mA' + ('   (never touched by this script)' if ch != DRAIN_CH else ''))
        for name, m in (('Keithley 2100', self.ki), ('Agilent 34461A', self.ag), ('Keithley 2701', self.kg)):
            if m is not None:
                log(f'{name}: {m.query("*IDN?").strip()}')
        log(f'gate: Zotino ch {self.a.channel} via {EXP} (not read back; set it with "gate" or a sweep)')

    # ---- meters
    def conf_meters(self):
        if self.ki:
            self.ki.write('*CLS'); self.ki.write('CONF:CURR:DC 0.1'); self.ki.write('CURR:DC:NPLC 1'); self.ki.write('SAMP:COUN 1')
        if self.ag:
            self.ag.write('*CLS'); self.ag.write('CONF:VOLT:DC 10'); self.ag.write('VOLT:DC:NPLC 1'); self.ag.write('VOLT:DC:IMP:AUTO ON')
        if self.kg:
            self.kg.write('*CLS'); self.kg.write(':INIT:CONT OFF'); self.kg.write(':TRIG:COUN 1'); self.kg.write(':SAMP:COUN 1')
            self.kg.write(":SENS:FUNC 'VOLT:DC'"); self.kg.write(':SENS:VOLT:DC:RANG 10'); self.kg.write(':SENS:VOLT:DC:NPLC 1')
            self.kg.write(':FORM:ELEM READ'); self.kg.write(':SENS:VOLT:DC:IDIV OFF'); self.kg.write(':SENS:VOLT:DC:AVER:STAT OFF')
        time.sleep(0.5)

    def i_d(self, std=False):
        """mean of --navg readings (Keithley 2100, NPLC 1); std=True also returns their standard deviation"""
        if self.ki:
            x = np.array([fnum(self.ki.query('READ?')) for _ in range(self.a.navg)])
        else:
            x = np.array([float(self.rig.query(f':MEAS:CURR? CH{DRAIN_CH}'))])
        return (float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0) if std else float(x.mean())

    def v_d(self):
        if self.ag:
            return fnum(self.ag.query('READ?'))
        return float(self.rig.query(f':MEAS:VOLT? CH{DRAIN_CH}'))

    def v_g(self):
        return fnum(self.kg.query('READ?')) if self.kg else self.gate.v

    # ---- drain supply
    def d_set(self, v):
        v = round(min(max(float(v), 0.0), self.a.vd_cap), 3)
        self.rig.write(f':SOUR{DRAIN_CH}:VOLT {v:.3f}')
        back = float(self.rig.query(f':SOUR{DRAIN_CH}:VOLT?'))
        if abs(back - v) > 0.0015:
            raise Abort(f'Rigol CH{DRAIN_CH} reads {back}, sent {v:.3f}')
        return v

    def arm(self):
        ch, cc = DRAIN_CH, self.a.cc
        ovp, ocp = self.a.vd_cap + 0.2, cc + 0.01
        self.rig.write(f':SOUR{ch}:CURR {cc:.4f}')
        self.rig.write(f':OUTP:OVP:VAL CH{ch},{ovp:.3f}'); self.rig.write(f':OUTP:OVP CH{ch},ON')
        self.rig.write(f':OUTP:OCP:VAL CH{ch},{ocp:.4f}'); self.rig.write(f':OUTP:OCP CH{ch},ON')
        self.rig.write(f':OUTP:OCP:CLEAR CH{ch}'); self.rig.write(f':OUTP:OVP:CLEAR CH{ch}')
        time.sleep(0.2)
        got = (float(self.rig.query(f':SOUR{ch}:CURR?')), float(self.rig.query(f':OUTP:OVP:VAL? CH{ch}')),
               float(self.rig.query(f':OUTP:OCP:VAL? CH{ch}')))
        if abs(got[0] - cc) > 1e-4 or abs(got[1] - ovp) > 1e-3 or abs(got[2] - ocp) > 1e-4:
            raise Abort(f'Rigol CH{ch} protection readback {got}')
        log(f'Rigol CH{ch}: CC {cc*1e3:.0f} mA, OVP {ovp:.2f} V, OCP {ocp*1e3:.0f} mA')

    def power_up(self):
        """gate to pinch-off FIRST, then the drain output on at 0 V"""
        if self.rig.query(f':OUTP? CH{DRAIN_CH}').strip() == 'ON' and float(self.rig.query(f':SOUR{DRAIN_CH}:VOLT?')) > 0.01:
            raise Abort('Rigol CH1 is already ON above 0 V: run "off" first')
        self.conf_meters()
        log(f'gate -> {self.a.vg_off:+.3f} V (pinch-off) before the drain')
        self.gate.set(self.a.vg_off); time.sleep(0.3)
        self.d_set(0.0); self.arm()
        self.rig.write(f':OUTP CH{DRAIN_CH},ON'); time.sleep(0.5)
        i0 = self.i_d()
        log(f'drain output ON at 0 V: I_D {i0*1e6:.2f} uA, V_G {self.v_g():+.4f} V')

    def d_chip(self, vd):
        """drain at the transistor to vd through the board's series feed resistance (--rfeed): setpoint = vd + I*R, iterated.
        Returns False when the setpoint cap (--vd-cap) is reached (current too high for this V_D through R)."""
        R = self.a.rfeed
        if R <= 0:
            self.d_set(vd); return True
        i = getattr(self, 'i_last', 0.0)
        for _ in range(6):
            vs = vd + max(i, 0.0) * R
            if vs > self.a.vd_cap:
                self.d_set(self.a.vd_cap); return False
            self.d_set(vs); time.sleep(0.25)
            i = float(np.mean([fnum(self.ki.query('READ?')) for _ in range(2)])) if self.ki else self.i_d()
            self.i_last = i
            if abs(vs - i * R - vd) < 0.003:
                break
        return True

    def drain_to_zero(self):
        cur = float(self.rig.query(f':SOUR{DRAIN_CH}:VOLT?'))
        for v in np.arange(cur, -1e-9, -0.2)[1:].tolist() + [0.0]:
            self.d_set(v); time.sleep(0.1)

    def shutdown(self):
        """drain to 0 and output off FIRST, then the gate back to 0 V"""
        try:
            self.drain_to_zero()
        finally:
            self.rig.write(f':OUTP CH{DRAIN_CH},OFF'); time.sleep(0.3)
            log(f'Rigol CH{DRAIN_CH} output {self.rig.query(f":OUTP? CH{DRAIN_CH}").strip()}')
            self.gate.set(0.0)
            log('gate -> 0 V')

    def point(self, vg, vd):
        time.sleep(self.a.delay)
        i, i_std = self.i_d(std=True)
        time.sleep(0.3); vdm = self.v_d()          # Rigol V readback lags a step (12/04): read it after the current
        rig_i = float(self.rig.query(f':MEAS:CURR? CH{DRAIN_CH}'))
        mode = self.rig.query(f':OUTP:MODE? CH{DRAIN_CH}').strip()
        if self.rig.query(f':OUTP:OCP:QUES? CH{DRAIN_CH}').strip() == 'YES' or \
           self.rig.query(f':OUTP:OVP:QUES? CH{DRAIN_CH}').strip() == 'YES':
            raise Abort('Rigol CH1 OCP/OVP tripped')
        vset = float(self.rig.query(f':SOUR{DRAIN_CH}:VOLT?')); self.i_last = i
        return dict(vg_set=vg, vd_set=vd, vg=self.v_g(), vd=vdm, i=i, i_std=i_std, i_rigol=rig_i, mode=mode, t=time.time(),
                    vset=vset, vd_chip=vset - i * self.a.rfeed)

    def over(self, p):
        return abs(p['i']) > self.a.iabort or abs(p['i'] * p['vd']) > self.a.pmax or p['mode'] == 'CC'

    # ---- sweeps
    def transfer(self, vgs, vds):
        rows = []
        for vd in vds:
            self.gate.set(self.a.vg_off); self.d_set(vd); time.sleep(0.3)
            for vg in vgs:
                self.gate.set(vg); ok = self.d_chip(vd); p = self.point(vg, vd); rows.append(p)
                log(f'  transfer V_D {vd:.2f}: V_G {p["vg"]:+.3f} V  I_D {p["i"]*1e3:8.4f} mA  V_D(chip) {p["vd_chip"]:.4f} V  set {p["vset"]:.3f} V')
                if not ok:
                    log(f'  drain setpoint at the {self.a.vd_cap} V cap (I*R too large): rest of row skipped'); break
                if self.over(p):
                    log(f'  limit (I {p["i"]*1e3:.2f} mA, P {p["i"]*p["vd"]*1e3:.1f} mW, {p["mode"]}): rest of row skipped'); break
            self.gate.set(self.a.vg_off); self.drain_to_zero()
        return rows

    def output(self, vgs, vds):
        rows = []
        for vg in vgs:
            self.d_set(0.0); self.gate.set(vg); time.sleep(0.3)
            for vd in vds:
                ok = self.d_chip(vd); p = self.point(vg, vd); rows.append(p)
                log(f'  output V_G {vg:+.2f}: V_D(chip) {p["vd_chip"]:.4f} V  I_D {p["i"]*1e3:8.4f} mA  set {p["vset"]:.3f} V')
                if not ok:
                    log(f'  drain setpoint at the {self.a.vd_cap} V cap (I*R too large): rest of row skipped'); break
                if self.over(p):
                    log(f'  limit (I {p["i"]*1e3:.2f} mA, P {p["i"]*p["vd"]*1e3:.1f} mW, {p["mode"]}): rest of row skipped'); break
            self.drain_to_zero(); self.gate.set(self.a.vg_off)
        return rows


def save(rows, kind, a):
    os.makedirs(a.out, exist_ok=True)
    stamp = datetime.now().strftime('%m%d_%H%M%S')
    f = f'{a.out}/{a.device}_{kind}_{stamp}.npz'
    keys = ['vg_set', 'vd_set', 'vg', 'vd', 'i', 'i_std', 'i_rigol', 't', 'vset', 'vd_chip']
    np.savez(f, **{k: np.array([r[k] for r in rows], float) for k in keys}, mode=np.array([r['mode'] for r in rows]),
             kind=kind, meta=json.dumps(vars(a), default=str), log='\n'.join(LOG))
    log(f'saved {f}')
    return f


def plan(a, p):
    log(f'gate channel Zotino {a.channel}, pinch-off/idle gate {a.vg_off} V, drain cap {a.vd_cap} V, CC {a.cc*1e3:.0f} mA, '
        f'row stop at I > {a.iabort*1e3:.0f} mA or P > {a.pmax*1e3:.0f} mW, delay {a.delay} s')
    if a.cmd in ('transfer', 'run', 'plan'):
        log(f'transfer: V_G {p["tr_vg"][0]}..{p["tr_vg"][-1]} V ({len(p["tr_vg"])} pts) at V_D {[float(x) for x in p["tr_vd"]]} V')
    if a.cmd in ('output', 'run', 'plan'):
        log(f'output: V_D {p["out_vd"][0]}..{p["out_vd"][-1]} V ({len(p["out_vd"])} pts) at V_G {[float(x) for x in p["out_vg"]]} V')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['check', 'plan', 'gate', 'transfer', 'output', 'run', 'off'])
    ap.add_argument('value', nargs='?', type=float)
    ap.add_argument('--preset', choices=list(PRESETS), default='quick')
    ap.add_argument('--device', default='HEMT')
    ap.add_argument('--channel', type=int, default=30, help='Zotino channel, 0-indexed (30 = second to last; user 12/04)')
    ap.add_argument('--imeter', choices=['k2100', 'rigol'], default='k2100', help='I_D: Keithley 2100 in series or Rigol readback')
    ap.add_argument('--vd', choices=['agilent', 'rigol'], default='rigol', help='V_D: Agilent on the drain or Rigol readback')
    ap.add_argument('--vg', choices=['k2701', 'set'], default='set', help='V_G: Keithley 2701 on the gate or the setpoint')
    ap.add_argument('--vg-off', type=float, default=-1.5, help='gate while the drain ramps (V, below pinch-off)')
    ap.add_argument('--vd-cap', type=float, default=1.5, help=f'drain setpoint cap (V, <= {VD_CAP})')
    ap.add_argument('--cc', type=float, default=0.040, help='Rigol CH1 current limit (A); OCP = cc + 10 mA')
    ap.add_argument('--iabort', type=float, default=0.035, help='row stop above this I_D (A)')
    ap.add_argument('--pmax', type=float, default=0.060, help='row stop above this I_D*V_D (W); abs max 180 mW')
    ap.add_argument('--rfeed', type=float, default=0.0, help='series drain-feed resistance on the board (ohm); compensated (amp board: 1000)')
    ap.add_argument('--delay', type=float, default=0.5)
    ap.add_argument('--navg', type=int, default=10, help='I_D readings averaged per point (std saved as i_std)')
    ap.add_argument('--out', default=OUT_DEFAULT)
    a = ap.parse_args()
    if a.vd_cap > VD_CAP or not VG_MIN <= a.vg_off <= -0.5:
        sys.exit(f'--vd-cap <= {VD_CAP} V and --vg-off in [{VG_MIN}, -0.5] V')
    p = PRESETS[a.preset]
    if a.cmd == 'plan':
        return plan(a, p)
    b = Bench(a)
    if a.cmd == 'check':
        return b.status()
    if a.cmd == 'gate':
        if a.value is None:
            sys.exit('give the gate voltage')
        b.gate.set(a.value); return log(f'gate set to {a.value:+.4f} V (Zotino ch {a.channel})')
    if a.cmd == 'off':
        return b.shutdown()
    plan(a, p)
    try:
        b.power_up()
        here, files = os.path.dirname(os.path.abspath(__file__)), {}
        if a.cmd in ('transfer', 'run'):
            files['transfer'] = f = save(b.transfer(p['tr_vg'], [v for v in p['tr_vd'] if v <= a.vd_cap]), 'transfer', a)
            subprocess.run([sys.executable, os.path.join(here, 'plot_hemt.py'), f])
        if a.cmd in ('output', 'run'):
            files['output'] = f = save(b.output(p['out_vg'], [v for v in p['out_vd'] if v <= a.vd_cap]), 'output', a)
            subprocess.run([sys.executable, os.path.join(here, 'plot_hemt.py'), f])
        b.shutdown()
        if len(files) == 2:            # 4-panel summary with error bars
            subprocess.run([sys.executable, os.path.join(here, 'plot_hemt4.py'), files['transfer'], files['output']])
        announce(f'HEMT {a.cmd} sweep completed')
    except BaseException as e:
        log(f'ABORT: {type(e).__name__}: {e}')
        try:
            b.shutdown()
        finally:
            announce(f'HEMT sweep aborted, {type(e).__name__}', fail=True)
        raise


if __name__ == '__main__':
    main()
