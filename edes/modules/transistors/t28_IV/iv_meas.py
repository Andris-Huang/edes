"""T28 single-transistor IV measurement (reusable).

    python iv_meas.py check                       # power-up + wiring check (leaves rails/supplies on at 0 V bias)
    python iv_meas.py delay                       # settling-time test (needs `check` state, or runs check first)
    python iv_meas.py sweep --preset quick        # IV sweep, then everything off
    python iv_meas.py run   --preset quick        # check -> delay -> sweep -> off in one go
    python iv_meas.py off                         # bias to 0, Siglent off, VDD18 off, VDD09 off
Options: --preset quick|fine, --device M5 --polarity nmos --flavor ulvt --W 8u --L 30n,
         --delay <s> (settling delay per set), --navg N, --rd <ohm> --rs <ohm> (cable compensation, default 0 = off),
         --out <dir>.

Wiring (11/05/2026, RT, chip in the cryo chamber):
  Siglent SPD3303X-E  CH1 -> drain, CH2 -> gate (10 mV set resolution, no OVP/OCP -> CC limit + software caps)
  Rigol DP822A        CH1 -> VDD09, CH2 -> VDD18 (pMOS drains + ESD diodes); OVP/OCP armed
  Agilent 34461A      drain voltage
  Keithley 2100       drain current (series ammeter)
  Keithley 2701       gate voltage

pMOS (--polarity pmos): the source is tied to VDD09 ON CHIP, the drain is biased by Siglent CH1. All grid values are
  magnitudes (V_SG, V_SD). V_S cannot be measured and drops by I*R_s on the VDD09 line, so:
  * V_S0 (VDD09 at the chip at zero current, incl. the Rigol offset) is measured in `check`: gate at 0 V (pMOS on),
    drain stepped 0.80 -> 0.90 V, zero crossing of I_D(V_d) -> V_S0.
  * targets: V_g = V_S0 - |I| R_s - V_SG, V_d = V_S0 - |I|(R_s + R_d) - V_SD (R_s/R_d via --rs/--rd, default 0 -> the
    raw data keep V_d, V_g, I so plot_iv.py can redo the correction with any R_s).
  * the pMOS current flows INTO the drain supply. The SPD3303X-E cannot sink (only its ~1.3 kOhm bleed), so once
    |I_D| exceeds ~V_d/1.3 kOhm the drain floats up; this is detected (drain meter above setpoint by more than
    |I|*30 ohm + 30 mV) -> `check` aborts, a sweep marks the rest of that V_SG curve NaN (sink_limited flag).
  * VDD09 supplies the whole pMOS current: Rigol CH1 CC 20 mA / OCP 25 mA / abort 18 mA in pMOS mode.

Safety:
  * every setpoint is clamped to a hard cap, rounded to 10 mV (Siglent) / 1 mV (Rigol), sent as a fixed '%.2f'/'%.3f'
    string and read back; any mismatch aborts.
  * the drain is servoed on the Agilent reading (IR drop of ammeter + cables), setpoint never above V_SET_MAX_D;
    the measured drain voltage (minus I*R if compensation is on) must stay <= V_CHIP_MAX + 0.02 V.
  * rails up first (VDD09 then VDD18, 0.1 V steps), bias down first at the end.
  * abort -> bias 0 V, Siglent off, VDD18 off, VDD09 off, failure announcement.
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
import numpy as np
import pyvisa as visa
from tqdm import tqdm

# ------------------------------------------------------------------ configuration
DATE = datetime.now().strftime('%m%d%Y')
OUT_DEFAULT = f'/home/electron/data/xtor_IV_RT_{DATE}'

ADDR = dict(siglent='TCPIP::192.168.169.101::INSTR',
            rigol='USB0::6833::3601::DP8L251900013::0::INSTR',
            agilent='USB0::2391::7175::MY53200916::0::INSTR',
            k_i='USB0::1510::8448::1243106::0::INSTR',
            k_g='TCPIP::192.168.169.107::1394::SOCKET')
DRAIN, GATE = 1, 2            # Siglent channels
VDD09, VDD18 = 1, 2           # Rigol channels

V_CHIP_MAX = 0.90             # max drain / gate voltage at the transistor
V_SET_MAX_D = 1.00            # cap on the drain setpoint (headroom only for the IR drop); --vset-max, <= 1.5 V
V_SET_MAX_D_LIMIT = 1.5       # user 11/05: ~2 V for a split second survived, continuous 2 V would not
V_SET_MAX_G = 0.92            # hard cap on the gate setpoint (gate draws no current)
I_CC_D, I_CC_G = 0.02, 0.01   # Siglent CC limits (10 mA resolution)
I_ABORT = 0.015               # |I_D| abort (M5 8u/30n nMOS ULVT: 8 mA max at 4 K)
# VDD18: 11/05/2026 the rail conducts like a forward-biased diode to ground (7 mA at 0.84 V, not shorted per user),
# so it is held at 0.60 V, below the diode knee, instead of 1.8 V (pads <= 0.9 V -> pad-to-VDD18 diodes <= 0.3 V).
RAIL = {VDD09: 0.90, VDD18: 0.60}             # target rail voltages at the chip
RAIL_OVP = {VDD09: 1.00, VDD18: 0.80}
RAIL_CC, RAIL_OCP = 0.005, 0.010
RAIL_I_ABORT = {VDD09: 0.004, VDD18: 0.0005}  # DP822A CH2 reads in 1 mA steps -> any reading aborts
RAIL_STEP = {VDD09: 0.1, VDD18: 0.05}
# Rigol output offset (terminal - setpoint). 11/03/2026 DMM test: +46.7 mV at 0.9 V (CH2, sense on).
# Setpoint = target - offset, i.e. the rails sit at/below target (harmless for ESD biasing).
# 11/05/2026 23:38: in-situ pMOS zero-current scan gave VDD09 at the chip = 0.8565 V for setpoint 0.853 V -> +4 mV
# (as the 10/30 isolated-ground test, +3.5 mV); the 47 mV was the old ground-loop value. VDD18 left at 47 mV
# (held below its diode knee anyway, not verifiable).
RIGOL_OFFSET = {VDD09: 0.004, VDD18: 0.047}

PRESETS = {
    'quick': dict(VDS=np.linspace(0, 0.9, 5), VGS=np.linspace(0, 0.9, 20)),
    'fine':  dict(VDS=np.arange(0, 0.9001, 0.05),
                  VGS=np.concatenate([np.arange(0, 0.1, 0.05), np.arange(0.1, 0.6, 0.02), np.arange(0.6, 0.91, 0.05)])),
}
RAIL_PMOS_VDD09 = dict(cc=0.020, ocp=0.025, abort=0.018)   # pMOS: VDD09 = source supply
R_UP_MAX = 30.0               # ohm, max legit resistance supply -> drain meter (pMOS sink-limit detection)
SINK_TOL = 0.03               # V
VDS_TOL = 0.010               # drain servo tolerance (V)
VGS_TOL = 0.010
MAX_ITER = 8
I_RANGE = 0.1                 # Keithley 2100 current range (A); 0.01 for better resolution if I < 10 mA

# ------------------------------------------------------------------ helpers
LOG = []


def log(msg):
    line = f'{datetime.now().strftime("%H:%M:%S")} {msg}'
    tqdm.write(line)
    sys.stdout.flush()
    LOG.append(line)


def announce(text, fail=False):
    log(f'[announce] {text}')
    try:
        subprocess.run([os.path.expanduser('~/.claude/announce.sh')] + (['--fail'] if fail else []) + [text],
                       timeout=60)
    except Exception as e:
        log(f'announce failed: {e}')


class Abort(Exception):
    pass


class SinkLimited(Exception):
    pass


def fnum(s):
    s = s.strip().split(',')[0]
    while s and s[-1].isalpha():
        s = s[:-1]
    return float(s)


class Bench:
    def __init__(self, rd=0.0, rs=0.0, delay=0.1, pol='nmos'):
        rm = visa.ResourceManager()
        self.sig = rm.open_resource(ADDR['siglent']); self.sig.timeout = 5000
        self.rig = rm.open_resource(ADDR['rigol']); self.rig.timeout = 5000
        self.ag = rm.open_resource(ADDR['agilent']); self.ag.timeout = 10000
        self.ki = rm.open_resource(ADDR['k_i']); self.ki.timeout = 10000
        self.kg = rm.open_resource(ADDR['k_g'], read_termination='\n', write_termination='\n'); self.kg.timeout = 10000
        self.rd, self.rs, self.delay = rd, rs, delay
        self.set = {DRAIN: None, GATE: None}
        self.isign = 1.0
        self.drop = 0.0
        self.pol = pol
        self.vs0 = np.nan             # pMOS: VDD09 at the chip, zero current
        if pol == 'pmos':
            RAIL_I_ABORT[VDD09] = RAIL_PMOS_VDD09['abort']
        for k in ('sig', 'rig', 'ag', 'ki', 'kg'):
            log(f'{k}: {getattr(self, k).query("*IDN?").strip()}')

    # ---------------- meters
    def config_meters(self, nplc=1):
        self.ag.write('CONF:VOLT:DC 10'); self.ag.write(f'VOLT:DC:NPLC {nplc}'); self.ag.write('TRIG:SOUR IMM')
        self.ag.write('VOLT:DC:IMP:AUTO ON')   # >10 GOhm input on the 10 V range (default 10 MOhm), 11/08
        assert self.ag.query('VOLT:DC:IMP:AUTO?').strip() == '1', 'Agilent not in >10 GOhm mode'
        self.ki.write(f'CONF:CURR:DC {I_RANGE}'); self.ki.write(f'CURR:DC:NPLC {nplc}')
        self.ki.write('TRIG:SOUR IMM'); self.ki.write('SAMP:COUN 1')
        self.kg.write(':INIT:CONT OFF'); self.kg.write(':TRIG:COUN 1'); self.kg.write(':SAMP:COUN 1')
        self.kg.write(":SENS:FUNC 'VOLT:DC'"); self.kg.write(':SENS:VOLT:DC:RANG 10')
        self.kg.write(f':SENS:VOLT:DC:NPLC {nplc}'); self.kg.write(':FORM:ELEM READ')
        self.kg.write(':SENS:VOLT:DC:IDIV OFF'); self.kg.write(':SENS:VOLT:DC:AVER:STAT OFF')   # >10 GOhm input (no 10 MOhm divider); default filter (moving 10, 0.1 % window) smears small steps (11/08)
        time.sleep(0.5)
        assert self.kg.query(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF') and self.kg.query(':SENS:VOLT:DC:AVER:STAT?').strip() in ('0', 'OFF'), '2701 not in >10 GOhm / filter-off mode'

    def vd(self):
        return fnum(self.ag.query('READ?'))

    def vg(self):
        return fnum(self.kg.query('READ?'))

    def i_raw(self, n=1):
        if n == 1:
            return fnum(self.ki.query('READ?'))
        self.ki.write(f'SAMP:COUN {n}')
        r = np.array([float(x) for x in self.ki.query('READ?').strip().split(',')])
        self.ki.write('SAMP:COUN 1')
        return r

    def idr(self, n=1):
        """drain current, positive into the drain for nMOS (sign fixed in check)"""
        i = self.isign * self.i_raw(n)
        if np.any(np.abs(i) > I_ABORT) or np.any(np.abs(i) > 1e30):
            raise Abort(f'|I_D| = {np.max(np.abs(i))*1e3:.2f} mA > {I_ABORT*1e3:.0f} mA')
        return i

    # ---------------- Siglent (drain/gate)
    def sstat(self):
        return int(self.sig.query('SYST:STAT?'), 16)

    def s_is_on(self, ch):
        return bool(self.sstat() >> (3 + ch) & 1)

    def s_set(self, ch, v):
        cap = V_SET_MAX_D if ch == DRAIN else V_SET_MAX_G
        v = float(v)
        if not np.isfinite(v):
            raise Abort(f'non-finite setpoint for CH{ch}')
        v = round(min(max(v, 0.0), cap), 2)
        if not (0.0 <= v <= cap):
            raise Abort(f'CH{ch} setpoint {v} outside 0..{cap}')
        if v == self.set[ch]:
            return v
        self.sig.write(f'CH{ch}:VOLT {v:.2f}')
        back = float(self.sig.query(f'CH{ch}:VOLT?'))
        if abs(back - v) > 0.006:
            raise Abort(f'Siglent CH{ch} setpoint reads {back} V, sent {v:.2f} V')
        self.set[ch] = v
        return v

    def s_check(self, where=''):
        st = self.sstat()
        for ch in (DRAIN, GATE):
            if (st >> (3 + ch) & 1) and (st >> (ch - 1) & 1):
                raise Abort(f'{where}: Siglent CH{ch} in constant-current mode')

    # ---------------- Rigol rails
    def r_meas(self, ch):
        return float(self.rig.query(f':MEAS:VOLT? CH{ch}')), float(self.rig.query(f':MEAS:CURR? CH{ch}'))

    def r_set(self, ch, v):
        cap = RAIL[ch]
        v = round(min(max(float(v), 0.0), cap), 3)
        self.rig.write(f':SOUR{ch}:VOLT {v:.3f}')
        back = float(self.rig.query(f':SOUR{ch}:VOLT?'))
        if abs(back - v) > 0.0015:
            raise Abort(f'Rigol CH{ch} setpoint reads {back} V, sent {v:.3f} V')
        return v

    def r_check(self, where=''):
        for ch in (VDD09, VDD18):
            v, i = self.r_meas(ch)
            n = 0
            while (i > RAIL_I_ABORT[ch] or v > RAIL_OVP[ch]) and n < 3:   # readback spikes on steps: confirm
                log(f'  {where}: Rigol CH{ch} reads {v:.3f} V {i*1e3:.2f} mA, re-reading')
                time.sleep(0.5); v, i = self.r_meas(ch); n += 1
            if i > RAIL_I_ABORT[ch] or v > RAIL_OVP[ch]:
                raise Abort(f'{where}: Rigol CH{ch} {v:.3f} V {i*1e3:.2f} mA (persistent)')
            if self.rig.query(f':OUTP:OCP:QUES? CH{ch}').strip() == 'YES' or \
               self.rig.query(f':OUTP:OVP:QUES? CH{ch}').strip() == 'YES':
                raise Abort(f'{where}: Rigol CH{ch} protection tripped')

    def rails_up(self):
        if self.rig.query(f':OUTP? CH{VDD09}').strip() == 'ON' and self.rig.query(f':OUTP? CH{VDD18}').strip() == 'ON':
            log('rails already on'); self.r_check('rails'); return
        for ch in (VDD18, VDD09):          # configure everything with outputs off
            if self.rig.query(f':OUTP? CH{ch}').strip() == 'ON':
                raise Abort(f'Rigol CH{ch} on in an unexpected state, run `off` first')
            self.r_set(ch, 0.1)
            cc, ocp = (RAIL_PMOS_VDD09['cc'], RAIL_PMOS_VDD09['ocp']) if (self.pol == 'pmos' and ch == VDD09) \
                else (RAIL_CC, RAIL_OCP)
            self.rig.write(f':SOUR{ch}:CURR {cc:.4f}')
            self.rig.write(f':OUTP:OVP:VAL CH{ch},{RAIL_OVP[ch]:.3f}'); self.rig.write(f':OUTP:OVP CH{ch},ON')
            self.rig.write(f':OUTP:OCP:VAL CH{ch},{ocp:.4f}'); self.rig.write(f':OUTP:OCP CH{ch},ON')
            self.rig.write(f':OUTP:OCP:CLEAR CH{ch}'); self.rig.write(f':OUTP:OVP:CLEAR CH{ch}')
            time.sleep(0.2)
            ocp_w, cc_w = ocp, cc                  # written values
            ovp = float(self.rig.query(f':OUTP:OVP:VAL? CH{ch}')); ocp = float(self.rig.query(f':OUTP:OCP:VAL? CH{ch}'))
            cc = float(self.rig.query(f':SOUR{ch}:CURR?'))
            if abs(ovp - RAIL_OVP[ch]) > 1e-3 or abs(ocp - ocp_w) > 1e-4 or abs(cc - cc_w) > 1e-4 or \
               self.rig.query(f':OUTP:OVP? CH{ch}').strip() != 'ON' or self.rig.query(f':OUTP:OCP? CH{ch}').strip() != 'ON':
                raise Abort(f'Rigol CH{ch} protection not armed (OVP {ovp}, OCP {ocp}, CC {cc})')
            log(f'Rigol CH{ch}: CC {cc*1e3:.1f} mA, OVP {ovp:.2f} V, OCP {ocp*1e3:.0f} mA armed')
        if self.pol == 'pmos':
            # pMOS source = VDD09: a gate at 0 V would turn it fully on while the rail comes up, so the gate output
            # is switched on at 0 V first and raised to the rail's expected terminal voltage before every rail step
            if self.s_is_on(DRAIN) or self.s_is_on(GATE):
                raise Abort('Siglent outputs on before the pMOS power-up, run `off` first')
            self.set[GATE] = None
            self.s_set(GATE, 0.0)
            self.sig.write(f'CH{GATE}:CURR {I_CC_G:.2f}')
            self.sig.write(f'OUTP CH{GATE},ON'); time.sleep(0.3)
        for ch in (VDD09, VDD18):
            target = round(RAIL[ch] - RIGOL_OFFSET[ch], 3)
            steps = list(np.round(np.arange(0.1, target - 1e-6, RAIL_STEP[ch]), 3)) + [target]
            track = self.pol == 'pmos' and ch == VDD09
            if track:
                self.s_set(GATE, min(steps[0] + RIGOL_OFFSET[VDD09], V_CHIP_MAX)); self.settle(self.vg, 0.6)
            self.r_set(ch, steps[0])
            self.rig.write(f':OUTP CH{ch},ON')
            for v in steps:
                if track:                                # gate first (>= source): pMOS stays off
                    g = round(min(v + RIGOL_OFFSET[VDD09] + 0.01, V_CHIP_MAX), 2)
                    self.s_set(GATE, g); vg_ = self.settle(self.vg, 0.6)
                    if vg_ < g - 0.03:
                        raise Abort(f'gate did not follow to {g:.2f} V during the pMOS rail ramp ({vg_:.3f} V)')
                self.r_set(ch, v); time.sleep(0.5)
                self.r_check(f'ramp CH{ch} {v:.2f} V')
                log(f'  rail CH{ch} set {v:.3f}: readback {self.r_meas(ch)[0]:.3f} V {self.r_meas(ch)[1]*1e3:.1f} mA')
                vd, vg = self.vd(), self.vg()
                if self.pol == 'pmos':
                    vg = 0.0                             # pMOS gate is held high (off) on purpose
                if track:
                    if abs(vd) > 0.3:
                        log(f'  note: pMOS drain at {vd:.3f} V during the VDD09 ramp (device leaking/on?)')
                    vd = 0.0
                if abs(vd) > 0.3 or abs(vg) > 0.3:      # bias pads should not follow a rail
                    raise Abort(f'pad follows rail CH{ch}: drain {vd:.3f} V gate {vg:.3f} V at rail set {v:.2f} V')
            v, i = self.r_meas(ch)
            log(f'VDD{"09" if ch == VDD09 else "18"} up: set {target:.3f} V (target {RAIL[ch]} - offset '
                f'{RIGOL_OFFSET[ch]*1e3:.0f} mV), readback {v:.3f} V {i*1e3:.3f} mA | pads: drain {self.vd()*1e3:.1f} mV, '
                f'gate {self.vg()*1e3:.1f} mV')

    def bias_on(self):
        st = self.sstat()
        if (st >> 2) & 3 != 1:
            raise Abort(f'Siglent not in independent mode (STAT {st:#x})')
        for ch, icc in ((GATE, I_CC_G), (DRAIN, I_CC_D)):    # gate first (pMOS: off before the drain is driven)
            if self.pol == 'nmos':
                v_init = 0.0
            elif ch == GATE:
                v_init = round(min(RAIL[VDD09], V_CHIP_MAX), 2)   # >= V_S: off
            else:
                v_init = round(RAIL[VDD09] - RIGOL_OFFSET[VDD09], 2)
            if not self.s_is_on(ch):
                self.set[ch] = None
                self.s_set(ch, v_init)
                self.sig.write(f'CH{ch}:CURR {icc:.2f}')
                if abs(float(self.sig.query(f'CH{ch}:CURR?')) - icc) > 1e-3:
                    raise Abort(f'Siglent CH{ch} CC limit not {icc} A')
                self.sig.write(f'OUTP CH{ch},ON'); time.sleep(0.3)
            else:
                self.set[ch] = None
                self.s_set(ch, v_init)
        time.sleep(0.5)
        self.s_check('bias on')

    def all_off(self):
        """bias to 0, Siglent off, VDD18 down + off, VDD09 down + off (never raises)"""
        if self.pol == 'pmos':
            return self.all_off_pmos()
        for f in (lambda: self.sig.write(f'CH{DRAIN}:VOLT 0.00'), lambda: self.sig.write(f'CH{GATE}:VOLT 0.00'),
                  lambda: time.sleep(0.5),
                  lambda: self.sig.write(f'OUTP CH{DRAIN},OFF'), lambda: self.sig.write(f'OUTP CH{GATE},OFF')):
            try:
                f()
            except Exception as e:
                log(f'off: {e}')
        for ch in (VDD18, VDD09):
            try:
                if self.rig.query(f':OUTP? CH{ch}').strip() == 'ON':
                    v = float(self.rig.query(f':SOUR{ch}:VOLT?'))
                    for x in np.round(np.arange(v, 0.05, -0.2), 3)[1:]:
                        self.rig.write(f':SOUR{ch}:VOLT {x:.3f}'); time.sleep(0.2)
                self.rig.write(f':OUTP CH{ch},OFF')
            except Exception as e:
                log(f'off rail CH{ch}: {e}')
        log('all off: Siglent CH1/CH2 off, Rigol VDD18/VDD09 off')

    def all_off_pmos(self):
        """pMOS: gate high (off) -> drain 0 V + off -> VDD18 down/off -> VDD09 down with the gate following -> gate off"""
        def tryf(f, what):
            try:
                f()
            except Exception as e:
                log(f'off ({what}): {e}')
        tryf(lambda: self.sig.write(f'CH{GATE}:VOLT {min(RAIL[VDD09], V_CHIP_MAX):.2f}'), 'gate high')
        time.sleep(0.8)
        tryf(lambda: self.sig.write(f'CH{DRAIN}:VOLT 0.00'), 'drain 0')
        # source AND body are on VDD09: the drain (1 mF, discharges only through the ~1 kOhm bleed) must be down
        # before VDD09 ramps, or the drain-body / drain-ESD diode to VDD09 gets forward-biased
        try:
            vd = self.wait_for(self.vd, 0.0, tol=0.05, timeout=15)
            log(f'  pMOS off: drain discharged to {vd*1e3:.0f} mV before the VDD09 ramp')
        except Exception as e:
            log(f'off (drain wait): {e}')
        tryf(lambda: self.sig.write(f'OUTP CH{DRAIN},OFF'), 'drain off')
        for ch in (VDD18, VDD09):
            try:
                if self.rig.query(f':OUTP? CH{ch}').strip() == 'ON':
                    v = float(self.rig.query(f':SOUR{ch}:VOLT?'))
                    for x in np.round(np.arange(v, 0.05, -0.1), 3)[1:]:
                        if ch == VDD09:                  # never step VDD09 below drain - 0.3 V (drain-body diode)
                            t0 = time.time()
                            while self.vd() > x + 0.3 and time.time() - t0 < 10:
                                time.sleep(0.2)
                        self.rig.write(f':SOUR{ch}:VOLT {x:.3f}'); time.sleep(0.3)
                        if ch == VDD09:                  # gate follows down, staying >= source
                            self.sig.write(f'CH{GATE}:VOLT {min(x + RIGOL_OFFSET[VDD09] + 0.01, V_CHIP_MAX):.2f}')
                self.rig.write(f':OUTP CH{ch},OFF')
            except Exception as e:
                log(f'off rail CH{ch}: {e}')
        tryf(lambda: self.sig.write(f'CH{GATE}:VOLT 0.00'), 'gate 0')
        tryf(lambda: self.sig.write(f'OUTP CH{GATE},OFF'), 'gate off')
        self.set = {DRAIN: None, GATE: None}
        log('all off (pMOS order): gate high, drain off, VDD18 off, VDD09 down with gate following, gate off')

    # ---------------- settling (SPD3303X-E: 0.2-0.5 s command latency; cannot sink -> falls with tau ~1.3 s unloaded)
    def settle(self, meter, t_min=None, dv=0.001, timeout=10.0):
        time.sleep(self.delay if t_min is None else t_min)
        t0, prev = time.time(), meter()
        while time.time() - t0 < timeout:
            time.sleep(0.2)
            v = meter()
            if abs(v - prev) < dv:
                return v
            prev = v
        return v

    def wait_for(self, meter, target, tol=0.01, timeout=15.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = meter()
            if abs(v - target) < tol:
                return v
            time.sleep(0.1)
        return v

    # ---------------- biasing with feedback
    def gate_target(self, mag, i_now=0.0):
        if self.pol == 'nmos':
            return mag + abs(i_now) * self.rs
        return max(self.vs0 - abs(i_now) * self.rs - mag, 0.0)      # V_SG > V_S0 -> gate at 0 V (max V_SG)

    def drain_target(self, mag, i_now=0.0):
        R = self.rd + self.rs
        if self.pol == 'nmos':
            return mag + abs(i_now) * R
        return max(self.vs0 - abs(i_now) * R - mag, 0.0)

    def _gate_to(self, v_set, target):
        v = self.s_set(GATE, v_set)
        if self.vg() > target + 0.02:                 # falling step: SPD3303X-E can't sink, wait for the bleed
            self.wait_for(self.vg, target, tol=0.005, timeout=30)
        return v, self.settle(self.vg)

    def set_gate(self, mag, i_now=0.0):
        """servo the gate (Keithley 2701): nMOS V_g = V_GS + I R_s, pMOS V_g = V_S0 - I R_s - V_SG"""
        if mag > V_CHIP_MAX + 1e-9:
            raise Abort(f'|VGS| target {mag} > {V_CHIP_MAX}')
        target = self.gate_target(mag, i_now)
        v, vg = self._gate_to(target + getattr(self, 'g_off', 0.0), target)
        for _ in range(MAX_ITER):
            if abs(vg - target) <= VGS_TOL / 2 or vg > target and abs(vg - target) <= VGS_TOL:
                break
            new = round(min(max(v + (target - vg), 0.0), V_SET_MAX_G), 2)
            if new == v:
                break
            v, vg = self._gate_to(new, target)
        if vg > V_CHIP_MAX + 0.02:
            raise Abort(f'gate {vg:.3f} V above {V_CHIP_MAX} V')
        self.g_off = v - vg
        return vg

    def set_drain(self, mag):
        """servo the drain on the Agilent reading. nMOS: V_d - I(R_d+R_s) = V_DS; pMOS: V_S0 - I(R_s+R_d) - V_d = V_SD.
        Returns (vd_meter, I, setpoint, n_iter). pMOS: raises SinkLimited if the drain can't be pulled down."""
        if mag > V_CHIP_MAX + 1e-9:
            raise Abort(f'|VDS| target {mag} > {V_CHIP_MAX}')
        tgt = self.drain_target(mag, 0.0)
        v = self.s_set(DRAIN, tgt + self.drop)
        vd = self.settle(self.vd); i = float(self.idr())
        n = 0
        for n in range(1, MAX_ITER + 1):
            tgt = self.drain_target(mag, i)
            if self.pol == 'pmos' and vd > tgt + VDS_TOL:      # falling: only possible if something sinks the current
                vd = self.wait_for(self.vd, tgt, tol=VDS_TOL, timeout=3); i = float(self.idr())
                if vd - v > abs(i) * R_UP_MAX + SINK_TOL:
                    raise SinkLimited(f'drain at {vd:.3f} V with setpoint {v:.2f} V, |I| {abs(i)*1e3:.3f} mA '
                                      f'(target {tgt:.3f} V): the drain supply cannot sink the pMOS current')
            err = tgt - vd
            if abs(err) <= VDS_TOL:
                break
            new = round(min(max(v + err, 0.0), V_SET_MAX_D), 2)
            if new == v:
                break
            v = self.s_set(DRAIN, new)
            vd = self.settle(self.vd); i = float(self.idr())
        vchip = vd - abs(i) * self.rd if self.pol == 'nmos' else vd + abs(i) * self.rd
        if vchip > V_CHIP_MAX + 0.02 or vd > V_SET_MAX_D + 0.02:
            raise Abort(f'drain {vd:.3f} V (chip est. {vchip:.3f} V) above limit')
        self.drop = max(v - vd, 0.0) if self.pol == 'nmos' else v - vd
        return vd, i, v, n


# ------------------------------------------------------------------ steps
def step_check(b, out):
    """rails up, bias supplies on at 0 V, then pad-by-pad wiring check"""
    b.config_meters()
    v0 = dict(vd=b.vd(), vg=b.vg(), i=b.i_raw())
    log(f'baseline (all off): drain {v0["vd"]*1e3:.1f} mV, gate {v0["vg"]*1e3:.1f} mV, I {v0["i"]*1e6:.2f} uA')
    b.rails_up()
    b.bias_on()
    res = {'baseline': v0}
    vd, vg = b.wait_for(b.vd, 0, 0.02), b.wait_for(b.vg, 0, 0.02)
    i = b.i_raw()
    log(f'bias 0/0: drain {vd*1e3:.1f} mV, gate {vg*1e3:.1f} mV, I {i*1e6:.2f} uA (background with rails on)')
    res['zero'] = dict(vd=vd, vg=vg, i=i)
    if abs(vd) > 0.05 or abs(vg) > 0.05:
        raise Abort(f'pads not at 0 V with bias at 0 (drain {vd:.3f}, gate {vg:.3f})')

    # drain only (transistor off)
    b.s_set(DRAIN, 0.10)
    vd = b.settle(b.vd, 0.6); vg, i = b.vg(), b.i_raw()
    b.r_check('drain 0.1'); b.s_check('drain 0.1')
    log(f'drain set 0.10 / gate 0: drain meter {vd:.3f} V, gate meter {vg*1e3:.1f} mV, I_off {i*1e6:.3f} uA')
    res['drain_only'] = dict(vg=vg, vd=vd, i=i)
    if abs(vd - 0.10) > 0.05:
        raise Abort(f'drain meter {vd:.3f} V does not follow the drain supply (0.10 V)')
    if abs(vg) > 0.05:
        raise Abort(f'gate meter {vg:.3f} V follows the drain supply - shorted or swapped?')
    if abs(i) > 200e-6:
        raise Abort(f'off current {i*1e6:.1f} uA at VGS=0 VDS=0.1 - drain-source short?')
    b.s_set(DRAIN, 0.0); b.wait_for(b.vd, 0, 0.01)

    # gate only
    b.s_set(GATE, 0.30)
    vg = b.settle(b.vg, 0.6); vd, i = b.vd(), b.i_raw()
    b.r_check('gate 0.3'); b.s_check('gate 0.3')
    log(f'gate set 0.30 / drain 0: gate meter {vg:.3f} V, drain meter {vd*1e3:.1f} mV, I {i*1e6:.2f} uA')
    res['gate_only'] = dict(vg=vg, vd=vd, i=i)
    if abs(vg - 0.30) > 0.06:
        raise Abort(f'gate meter {vg:.3f} V does not follow the gate supply (0.30 V) - gate wiring?')
    if abs(vd) > 0.05:
        raise Abort(f'drain meter {vd:.3f} V follows the gate supply - gate/drain shorted or swapped?')
    if abs(i - res['zero']['i']) > 50e-6:
        raise Abort(f'{i*1e6:.1f} uA with drain at 0 V - gate leakage through the ammeter?')
    g_off0 = 0.30 - vg                          # Siglent gate offset (set - meas)
    g_top = round(min(0.90, 0.90 + g_off0), 2)  # never put more than 0.9 V on the gate

    # gate ramp (ascending) at VDS = 0.1 V: transfer curve must turn on
    b.s_set(DRAIN, 0.10); b.settle(b.vd, 0.6)
    rows = []
    for g in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, g_top]:
        b.s_set(GATE, g)
        vg = b.settle(b.vg, 0.6); vd, i = b.vd(), b.i_raw()
        b.r_check(f'gate {g}'); b.s_check(f'gate {g}')
        if abs(i) > I_ABORT:
            raise Abort(f'{i*1e3:.2f} mA in the turn-on check')
        rows.append((g, vg, vd, i))
        log(f'  VG set {g:.2f}: gate {vg:.3f} V drain {vd:.3f} V I {i*1e6:9.2f} uA')
    rows = np.array(rows)
    res['turn_on'] = rows.tolist()
    b.s_set(DRAIN, 0.0); b.wait_for(b.vd, 0, 0.01)
    b.s_set(GATE, 0.0)          # gate decays slowly (no sink); every sweep starts by servoing the gate anyway
    ion, ioff = rows[-1, 3], res['drain_only']['i']
    if abs(ion) < 50e-6 or abs(ion) < 10 * abs(ioff):
        raise Abort(f'no turn-on: I(VG=0.9) {ion*1e6:.1f} uA vs I(VG=0) {ioff*1e6:.2f} uA')
    if not np.all(np.diff(np.abs(rows[:, 3])) > -5e-6):
        log('WARNING: |I| not monotonic in VG')
    b.isign = float(np.sign(ion))
    g_off = float(np.median(rows[:, 0] - rows[:, 1]))
    log(f'transistor alive: I_on {abs(ion)*1e3:.3f} mA (VGS {rows[-1,1]:.3f}, VDS {rows[-1,2]:.3f}), '
        f'I(VGS=0) {abs(ioff)*1e6:.3f} uA, on/off {abs(ion/ioff) if ioff else np.inf:.0f}; Keithley sign '
        f'{b.isign:+.0f}; Siglent gate offset (set - meas) {g_off*1e3:+.1f} mV')
    res.update(isign=b.isign, gate_offset=g_off)
    with open(f'{out}/check.json', 'w') as f:
        json.dump(res, f, indent=1)
    b.g_off = g_off
    return res


def step_check_pmos(b, out):
    """pMOS (source = VDD09 on chip): rails up, gate/drain start at ~V_S (off, V_SD = 0), wiring check,
    V_S0 from the I_D zero crossing, sink-capability test, turn-on at V_SD = 0.1 V"""
    b.config_meters()
    v0 = dict(vd=b.vd(), vg=b.vg(), i=b.i_raw())
    log(f'baseline (all off): drain {v0["vd"]*1e3:.1f} mV, gate {v0["vg"]*1e3:.1f} mV, I {v0["i"]*1e6:.2f} uA')
    b.rails_up()
    b.bias_on()
    vinit, dinit = b.set[GATE], b.set[DRAIN]
    res = {'baseline': v0}
    vg, vd = b.settle(b.vg, 0.6), b.settle(b.vd, 0.3)
    i = b.i_raw()
    log(f'gate {vinit:.2f} / drain {dinit:.2f} V set (pMOS off, V_SD~0): gate {vg:.3f} V drain {vd:.3f} V I {i*1e6:.2f} uA')
    if abs(vg - vinit) > 0.06 or abs(vd - dinit) > 0.06:
        raise Abort(f'pads do not follow their supplies (gate {vg:.3f} set {vinit:.2f}, drain {vd:.3f} set {dinit:.2f})')
    # gate wiring: step the gate down 0.1 V, drain must not move
    b.s_set(GATE, vinit - 0.10); vg = b.wait_for(b.vg, vinit - 0.10, 0.01, 30); vd = b.vd()
    log(f'gate set {vinit-0.10:.2f}: gate {vg:.3f} V drain {vd:.3f} V')
    if abs(vg - (vinit - 0.10)) > 0.03 or abs(vd - dinit) > 0.05:
        raise Abort(f'gate step not seen on the gate meter / seen on the drain (gate {vg:.3f}, drain {vd:.3f})')

    # V_S0: pMOS fully on (gate 0), drain stepped across V_S, zero crossing of I_D
    b.s_set(GATE, 0.0); b.wait_for(b.vg, 0.0, 0.01, 30)
    rows = []
    for v in np.round(np.arange(0.80, 0.9001, 0.02), 2):
        b.s_set(DRAIN, v); vd = b.settle(b.vd, 0.6); i = b.i_raw()
        b.r_check(f'VS0 drain {v}'); b.s_check(f'VS0 drain {v}')
        if abs(i) > I_ABORT:
            raise Abort(f'{i*1e3:.2f} mA in the V_S0 measurement')
        rows.append((v, vd, i))
        log(f'  V_S0 scan: drain set {v:.2f} meas {vd:.4f} V, I {i*1e6:9.2f} uA')
    rows = np.array(rows)
    res['vs0_scan'] = rows.tolist()
    # Neither supply sinks: above V_S the reverse current only lifts VDD09, below V_S the drain floats up once
    # |I| > Siglent bleed. Use only points where the drain is held at its setpoint, with normal (S->D) conduction.
    b.isign = float(np.sign(rows[0, 2])) or 1.0                 # drain 0.80 V < V_S: normal direction -> positive
    In = b.isign * rows[:, 2]
    held = (np.abs(rows[:, 1] - rows[:, 0]) < np.abs(rows[:, 2]) * R_UP_MAX + 0.01) & (In > 2e-6)
    vr, ir = b.r_meas(VDD09)
    if held.sum() >= 2:
        a1, a0 = np.polyfit(rows[held, 1], In[held], 1)
        b.vs0 = float(-a0 / a1)
        log(f'V_S0 = {b.vs0:.4f} V from {held.sum()} held points (I_D -> 0 extrapolation; on-resistance '
            f'{abs(1/a1):.1f} ohm); Rigol VDD09 readback {vr:.3f} V, setpoint {RAIL[VDD09]-RIGOL_OFFSET[VDD09]:.3f} V')
    else:
        b.vs0 = float(vr + RIGOL_OFFSET[VDD09])
        log(f'WARNING: drain never held below V_S (sink-limited), V_S0 taken as Rigol readback {vr:.3f} V + offset '
            f'{RIGOL_OFFSET[VDD09]*1e3:.0f} mV = {b.vs0:.3f} V (unverified)')
    res['vs0_held_points'] = int(held.sum())
    if not 0.75 < b.vs0 < 0.95:
        raise Abort(f'V_S0 {b.vs0:.3f} V implausible')

    # sink test at V_SD = 0.1 V, V_SG max: can the drain supply hold the drain below V_S?
    b.drop = 0.0
    try:
        vd, i, v, n = b.set_drain(0.10)
        log(f'sink OK at V_SD 0.1 V, V_SG max: drain {vd:.3f} V (set {v:.2f}), I {i*1e3:.3f} mA')
        res['sink_ok'] = True
    except SinkLimited as e:
        log(f'WARNING sink-limited at V_SD 0.1 V, V_SG max: {e}. High-current points will be flagged/skipped; '
            f'a current sink on the drain line is needed for them')
        res['sink_ok'] = False

    # turn-on: V_SG ascending at V_SD = 0.1
    b.set_drain(0.0)
    b.set_gate(0.0)
    rows = []
    for g in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        vg = b.set_gate(g)
        try:
            vd, i, v, n = b.set_drain(0.10); lim = ''
        except SinkLimited:
            vd, i, lim = b.vd(), float(b.idr()), ' (sink-limited: drain floats)'
        b.r_check(f'VSG {g}'); b.s_check(f'VSG {g}')
        rows.append((g, b.vs0 - vg, b.vs0 - vd, i))
        log(f'  V_SG {g:.2f}: gate {vg:.3f} V (V_SG~{b.vs0-vg:.3f}) drain {vd:.3f} V (V_SD~{b.vs0-vd:.3f}) '
            f'I {i*1e6:9.2f} uA{lim}')
    rows = np.array(rows)
    res['turn_on'] = rows.tolist()
    ion, ioff = rows[-1, 3], rows[0, 3]
    if abs(ion) < 50e-6 or abs(ion) < 10 * abs(ioff):
        raise Abort(f'no turn-on: I(V_SG max) {ion*1e6:.1f} uA vs I(V_SG=0) {ioff*1e6:.2f} uA')
    b.set_drain(0.0); b.set_gate(0.0)                           # off, V_SD = 0
    log(f'pMOS alive: I_on {ion*1e3:.3f} mA, I_off {ioff*1e6:.3f} uA')
    res.update(isign=b.isign, gate_offset=b.g_off, vs0=b.vs0)
    with open(f'{out}/check.json', 'w') as f:
        json.dump(res, f, indent=1)
    return res


def step_delay(b, out):
    """I_D step response (Keithley 2100, NPLC 0.02) to the supply-driven steps of a sweep (ascending gate,
    ascending drain, drain discharge through the on channel). Unloaded falling steps are not driven by the
    SPD3303X-E (tau ~1.3 s) and are handled by waiting on the meters instead."""
    b.ki.write('CURR:DC:NPLC 0.02')
    g9 = round(min(0.90, 0.90 + b.g_off), 2)
    tests = [('gate 0.45 -> 0.9 V @ VD 0.45', DRAIN, 0.45, GATE, 0.45, g9),
             ('drain 0 -> 0.45 V @ VG 0.9', GATE, g9, DRAIN, 0.0, 0.45),
             ('drain 0.45 -> 0.85 V @ VG 0.9', GATE, g9, DRAIN, 0.45, 0.85),
             ('drain 0.85 -> 0 V @ VG 0.9 (on)', GATE, g9, DRAIN, 0.85, 0.0)]
    data, settle = {}, []
    b.s_set(DRAIN, 0.0); b.wait_for(b.vd, 0, 0.01)
    for name, fch, fv, sch, v1, v2 in tests:
        b.s_set(fch, fv); b.s_set(sch, v1)
        b.settle(b.vg, 0.6); b.settle(b.vd, 0.3); time.sleep(0.5)
        b.s_set(sch, v2)
        t0 = time.time(); t, I = [], []
        while time.time() - t0 < 3.0:
            I.append(b.isign * float(b.ki.query('READ?'))); t.append(time.time() - t0)
        t, I = np.array(t), np.array(I)
        if np.any(np.abs(I) > I_ABORT):
            raise Abort(f'delay test {name}: {np.abs(I).max()*1e3:.2f} mA')
        fin = I[t > 2.0]
        f, sd = np.median(fin), np.std(fin)
        w = 9                                              # ~25 ms moving average against the NPLC 0.02 noise
        Ism = np.convolve(I, np.ones(w) / w, 'same')[w:-w]; tsm = t[w:-w]
        band = max(5 * sd / np.sqrt(w), 1e-3 * abs(f), 2e-6)
        out_ = np.abs(Ism - f) > band                      # settled: <1 % of the later points outside the band
        later_bad = np.cumsum(out_[::-1])[::-1] / np.arange(len(out_), 0, -1)
        ok = np.where(~out_ & (later_bad < 0.01))[0]
        ts = tsm[ok[0]] if len(ok) else tsm[-1]
        if 'on)' not in name:                              # supply-driven steps set the delay
            settle.append(ts)
        log(f'   I_D range during the step {I.min()*1e3:.3f} .. {I.max()*1e3:.3f} mA')
        data[name] = dict(t=t.tolist(), I=I.tolist(), final=f, std=sd, band=band, t_settle=ts)
        log(f'delay test {name}: settles to +-{band*1e6:.2f} uA in {ts*1e3:.0f} ms (final {f*1e3:.4f} mA, '
            f'{len(t)/3:.0f} S/s)')
    b.s_set(DRAIN, 0.0); b.wait_for(b.vd, 0, 0.01); b.s_set(GATE, 0.0)
    b.ki.write('CURR:DC:NPLC 1')
    rec = max(float(np.ceil(1.2 * max(settle) / 0.05) * 0.05), 0.1)
    log(f'recommended minimum delay after a set: {rec*1e3:.0f} ms (1.2 x slowest supply-driven settling '
        f'{max(settle)*1e3:.0f} ms), followed by the meter-settling check; drain discharges (1 mF) are waited on '
        f'the drain meter')
    with open(f'{out}/delay_test.json', 'w') as f:
        json.dump(dict(tests=data, recommended=rec), f)
    return rec


def step_sweep(b, out, args):
    p = PRESETS[args.preset]
    VDS = np.round(p['VDS'], 4); VGS = np.round(p['VGS'], 4)
    if VDS.max() > V_CHIP_MAX + 1e-9 or VGS.max() > V_CHIP_MAX + 1e-9 or VDS.min() < 0 or VGS.min() < 0:
        raise Abort('sweep grid outside 0..0.9 V')
    name = f'RT_{args.device}_{args.W}_{args.L}_{args.polarity}_{args.flavor}_{args.preset}_{datetime.now():%m%d_%H%M%S}'
    log(f'sweep {name}: {len(VGS)} VGS x {len(VDS)} VDS, N_avg {args.navg}, delay {b.delay*1e3:.0f} ms, '
        f'Rd {b.rd} ohm, Rs {b.rs} ohm')
    nG, nD = len(VGS), len(VDS)
    I = np.full((nG, nD, args.navg), np.nan); Vd = np.full((nG, nD), np.nan); Vg = np.full((nG, nD), np.nan)
    Vset = np.full((nG, nD), np.nan); niter = np.zeros((nG, nD), int); Rail = np.full((nG, 4), np.nan)
    sink = np.zeros((nG, nD), bool)
    t_start = time.time()
    fn = f'{out}/{name}.npz'

    def save():
        np.savez(fn, VGS=VGS, VDS=VDS, I=I, Vd_meas=Vd, Vg_meas=Vg, Vd_set=Vset, n_iter=niter, rails=Rail,
                 Rd=b.rd, Rs=b.rs, delay=b.delay, n_avg=args.navg, isign=b.isign, VS0=b.vs0, sink_limited=sink,
                 meta=json.dumps(vars(args)))

    bar = tqdm(total=nG * nD, desc=f'{args.device} IV', unit='pt', dynamic_ncols=True, file=sys.stdout)
    for a, vgs in enumerate(VGS):
        b.drop = 0.0
        if b.pol == 'nmos':
            b.s_set(DRAIN, 0.0); b.wait_for(b.vd, 0.0, tol=0.01)
        else:
            b.set_drain(0.0)                                  # V_SD = 0: drain at V_S (rising step, supply-driven)
        b.set_gate(vgs)
        for c, vds in enumerate(VDS):
            try:
                vd, i0, vs, n = b.set_drain(vds)
            except SinkLimited as e:
                log(f'|VGS| {vgs}: sink-limited from |VDS| {vds} on ({e}); rest of the curve skipped')
                sink[a, c:] = True
                bar.update(nD - c)
                break
            if b.rs:
                b.set_gate(vgs, i0)
            I[a, c] = b.idr(args.navg)
            Vd[a, c] = b.vd(); Vg[a, c] = b.vg(); Vset[a, c] = vs; niter[a, c] = n
            ia = abs(np.mean(I[a, c]))
            vchip = Vd[a, c] - ia * b.rd if b.pol == 'nmos' else Vd[a, c] + ia * b.rd
            if vchip > V_CHIP_MAX + 0.02 or Vg[a, c] > V_CHIP_MAX + 0.02:
                raise Abort(f'watchdog: drain {Vd[a, c]:.3f} V (chip est. {vchip:.3f} V) / gate {Vg[a, c]:.3f} V '
                            f'above {V_CHIP_MAX} V with drain setpoint {vs:.2f} V')
            b.s_check(f'VGS {vgs} VDS {vds}')
            bar.set_postfix_str(f'VGS {vgs:.2f} VDS {vds:.2f} I {np.mean(I[a, c])*1e3:.3f} mA')
            bar.update(1)
        Rail[a] = [*b.r_meas(VDD09), *b.r_meas(VDD18)]
        b.r_check(f'VGS {vgs}')
        if b.pol == 'nmos':
            b.s_set(DRAIN, 0.0)
        else:
            b.drop = 0.0; b.set_drain(0.0)
        Im = I[a].mean(-1)
        log(f'VGS {vgs:.3f} (meas {np.nanmean(Vg[a]):.3f}): I_D [mA] ' + ' '.join(f'{x*1e3:.4f}' for x in Im) +
            '' if nD <= 10 else f'|VGS| {vgs:.3f} (gate meas {np.nanmean(Vg[a]):.3f}) done: |I_D|(|VDS| max) '
            f'{abs(Im[-1])*1e3:.4f} mA')
        save()
    if b.pol == 'nmos':
        b.s_set(GATE, 0.0)
    else:
        b.set_drain(0.0); b.set_gate(0.0)                     # pMOS off, V_SD = 0
    bar.close()
    log(f'sweep done in {time.time()-t_start:.0f} s')
    save()
    log(f'saved {fn}')
    return fn


def main():
    global I_ABORT, I_CC_D, V_SET_MAX_D
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['check', 'delay', 'sweep', 'run', 'off'])
    ap.add_argument('--preset', default='quick', choices=list(PRESETS))
    ap.add_argument('--device', default='M5'); ap.add_argument('--polarity', default='nmos')
    ap.add_argument('--flavor', default='ulvt'); ap.add_argument('--W', default='8u'); ap.add_argument('--L', default='30n')
    ap.add_argument('--delay', type=float, default=None); ap.add_argument('--navg', type=int, default=10)
    ap.add_argument('--rd', type=float, default=0.0, help='drain cable resistance to compensate (ohm)')
    ap.add_argument('--rs', type=float, default=0.0, help='source/ground cable resistance to compensate (ohm)')
    ap.add_argument('--iabort', type=float, default=I_ABORT,
                    help='|I_D| software abort (A); Siglent drain CC = this rounded up to 10 mA + 10 mA')
    ap.add_argument('--vset-max', type=float, default=V_SET_MAX_D,
                    help='drain setpoint cap (V) for the IR-drop headroom; the measured drain stays <= 0.92 V')
    ap.add_argument('--out', default=OUT_DEFAULT)
    args = ap.parse_args()
    if args.polarity not in ('nmos', 'pmos'):
        sys.exit('polarity must be nmos or pmos')
    if not 0 < args.iabort <= 0.05:
        sys.exit('--iabort must be in (0, 0.05] A')
    I_ABORT = args.iabort
    if not V_CHIP_MAX <= args.vset_max <= V_SET_MAX_D_LIMIT:
        sys.exit(f'--vset-max must be in [{V_CHIP_MAX}, {V_SET_MAX_D_LIMIT}] V')
    V_SET_MAX_D = round(args.vset_max, 2)
    I_CC_D = round(np.ceil(I_ABORT / 0.01 - 1e-9) * 0.01 + 0.01, 2)
    os.makedirs(args.out, exist_ok=True)
    b = Bench(rd=args.rd, rs=args.rs, delay=args.delay or 0.9, pol=args.polarity)
    check = step_check if args.polarity == 'nmos' else step_check_pmos
    logfile = f'{args.out}/log_{args.step}_{datetime.now():%H%M%S}.txt'
    log(f'limits: |I_D| abort {I_ABORT*1e3:.0f} mA, Siglent drain CC {I_CC_D*1e3:.0f} mA, gate CC {I_CC_G*1e3:.0f} mA, '
        f'drain setpoint cap {V_SET_MAX_D} V, gate cap {V_SET_MAX_G} V')
    try:
        if args.step == 'off':
            b.all_off(); return
        b.config_meters()
        if args.step in ('check', 'run') or not b.s_is_on(DRAIN):
            check(b, args.out)
        else:
            c = json.load(open(f'{args.out}/check.json'))
            b.isign, b.g_off, b.vs0 = c['isign'], c['gate_offset'], c.get('vs0', np.nan)
            b.rails_up(); b.bias_on()
        if args.step in ('delay', 'run') and args.polarity == 'pmos':
            log(f'delay test is nMOS-only (steps defined for a grounded source); pMOS uses delay {b.delay*1e3:.0f} ms')
        elif args.step in ('delay', 'run'):
            rec = step_delay(b, args.out)
            if args.delay is None:
                b.delay = rec
        elif args.delay is None and os.path.exists(f'{args.out}/delay_test.json'):
            b.delay = json.load(open(f'{args.out}/delay_test.json'))['recommended']
        if args.step in ('sweep', 'run'):
            step_sweep(b, args.out, args)
            b.all_off()
            announce(f'{args.device} IV sweep succeeded')
        elif args.step == 'check':
            log('check passed: rails on, bias supplies on at 0 V')
    except (Abort, Exception, KeyboardInterrupt) as e:
        log(f'ABORT: {type(e).__name__}: {e}')
        b.all_off()
        announce(f'{args.device} IV test aborted, ' + ('interrupted' if isinstance(e, KeyboardInterrupt) else str(e)[:60]),
                 fail=True)
        raise
    finally:
        with open(logfile, 'w') as f:
            f.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
