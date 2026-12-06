"""pMOS IV with the drain on a SINKING supply (reusable).   python pmos_iv.py [--preset quick|fine] [--device M7 ...]

Wiring (11/05/2026, user swapped the CH1s for pMOS):
  Rigol DP822A CH1   -> pMOS drain (through the Keithley 2100 ammeter; Agilent 34461A on the drain)
                        sinks the pMOS current (tested to 5.3 mA, sink_test_rigol.py); readback current shows 0 then
  Siglent CH1        -> VDD09 = pMOS source AND body (n-well); 0.90 V
  Siglent CH2        -> gate (Keithley 2701)
  --swap-meters: Keithley 2701 on the drain and Agilent on the gate instead (M8 wiring, 11/06/2026)
  Rigol CH2          -> VDD18, held at 0.6 V (diode-like load, see iv_meas.py)
nMOS on the SAME wiring: --polarity nmos (source on chip ground, VDD09 only biases the ESD diodes; the Rigol sources
the drain current; drain setpoint up to --vset-max for the IR drop, watchdog 0.92 V on the measured drain).
iv_meas.py is the version for the original wiring (Siglent CH1 = drain, Rigol CH1 = VDD09).

--wiring rigol (12/01/2026, default; the map above is --wiring siglent):
  Rigol DP822A CH1   -> pMOS drain (Agilent 34461A on the PCB drain node)
  Rigol DP822A CH2   -> VDD09 (Keithley 2701 DCV on VDD09); setpoint trimmed so the 2701 reads the target
  Siglent CH2        -> gate (no gate meter: Siglent CH2 readback, 10 mV resolution)
  Keithley 2100      -> I_D (DC current, 100 mA range, in series with the drain as before)
  VDD18 not used. Siglent CH1 powers something else and is NEVER touched (not even its output state).
  Grids (12/03/2026): --preset quick = 0.1 V steps in V_SG and V_SD, default --no-comp; --preset fine = V_SG
  0, 0.05, 0.10..0.58 (20 mV), 0.60..0.90 (50 mV) x V_SD 50 mV, default --comp. --comp servos VDD09 (2701) and the
  drain (Agilent) at every point so the MEASURED V_S, V_SD, V_SG match the grid; --no-comp applies the set values and
  records the measured V_D, V_S (Vs_meas), V_G. Plot: plot_pmos_idvd.py <npz> --show (I_D vs measured V_SD).
  --supply-check: pMOS off, steps drain and VDD09, checks each meter follows only its own supply.

Rules: gate >= VDD09 while the device should be off (power-up/down); drain <= VDD09 always (drain-body and
drain-ESD diodes); every node <= 0.9 V. Grid values are magnitudes: V_SG, V_SD.
V_S is not measurable: V_S0 (VDD09 at the chip, zero current) comes from the I_D zero crossing with the pMOS on;
targets V_g = V_S0 - |I| R_s - V_SG, V_d = V_S0 - |I| (R_s + R_d) - V_SD (R via --rs/--rd, default 0; plot_iv.py
can redo the correction from the raw V_d, V_g, I).
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
import numpy as np
import pyvisa as visa
from tqdm import tqdm
from iv_meas import VDS_TOL, VGS_TOL, MAX_ITER, OUT_DEFAULT
# sweep grids (user 12/03/2026): |V_GS| (= V_SG) and |V_DS| (= V_SD) magnitudes
PRESETS = {
    'quick': dict(VDS=np.round(np.arange(0, 0.9001, 0.1), 4), VGS=np.round(np.arange(0, 0.9001, 0.1), 4)),
    'fine':  dict(VDS=np.round(np.arange(0, 0.9001, 0.05), 4),
                  VGS=np.round(np.concatenate([np.arange(0, 0.1, 0.05), np.arange(0.1, 0.6, 0.02),
                                               np.arange(0.6, 0.91, 0.05)]), 4)),
}
# --comp / --no-comp (pMOS, --wiring rigol). Default per preset: fine = WITH, quick = WITHOUT compensation.
#   with:    every point servos VDD09 (Rigol CH2) so the 2701 reads VDD09_SET and the drain (Rigol CH1) so the
#            Agilent reads V_S(meas) - V_SD; the gate (Siglent CH2) so its readback is V_S(meas) - V_SG
#   without: apply the set values (VDD09 setpoint trimmed once at zero current at power-up, drain setpoint
#            VDD09_SET - V_SD, gate VDD09_SET - V_SG) and record the measured V_D, V_S, V_G; plots use those
PRESET_COMP = {'quick': False, 'fine': True}
COMP = False
# gate-pad ESD diode to VDD09 (user 12/03/2026): conducts when V_G - VDD09 exceeds ~0.7 V at RT, so the gate never
# leads VDD09 by much: power-up/down move VDD09 and the gate together in RAMP_STEP steps, gate at most GATE_LEAD
# above VDD09 (measured); guard() aborts above GATE_LEAD_MAX. pMOS off = gate = VDD09 + GATE_LEAD.
RAMP_STEP = 0.05
GATE_LEAD = 0.01
GATE_LEAD_MAX = 0.10
VS_TOL = 0.003           # compensation: |V_S(2701) - VDD09_SET| tolerance (V), ~the 2701 jitter at NPLC 10
VDS_TOL = 0.002          # drain servo tolerance (V); was 10 mV (iv_meas): low-V_DS curves stepped when it re-corrected
VDD18_SET = 0.553        # --vdd18: Rigol CH2 setpoint (V); 0.553 = the old 'below the diode knee' value (~0.59 V readback)
VDD18_IABORT = 0.002     # VDD18 readback current that stops the ramp / aborts (A); Rigol CC 5 mA, OCP 10 mA
VDS_LIM_TOL = 0.010      # margin for flagging a drain target as not reached (floor / setpoint cap)

V_MAX = 0.90
VDD09_SET = 0.90
VDD09_MAX = V_MAX                 # --vdd09-comp raises this (supply setpoint, not the chip node)
VDD09_COMP = False                # --vdd09-comp: VDD09 setpoint = 0.9 V + |I| R_s so the chip source stays at ~V_S0
I_ABORT = 0.015                   # --iabort; VDD09 CC and the Rigol drain CC/OCP are derived from it
DRAIN_CC, DRAIN_OVP, DRAIN_OCP = 0.020, 1.0, 0.025
VDD09_CC = 0.02
POL = 'pmos'                      # --polarity
VSET_MAX_N = 1.0                  # nMOS drain setpoint cap (--vset-max, <= 1.5 V; user: brief ~2 V survived)
VDD09_CH, GATE_CH = 1, 2          # Siglent
DRAIN_CH, VDD18_CH = 1, 2         # Rigol
VDD09_RCH = 2                     # --wiring rigol: VDD09 on Rigol CH2 (VDD18 unused)
WIRING = 'rigol'                  # --wiring: 'rigol' (12/01/2026) or 'siglent' (11/05/2026 map)
SIGLENT_ADDR = 'TCPIP::192.168.169.235::INSTR'          # DHCP: was .101 until 11/2026
K2701_ADDR = 'TCPIP::192.168.169.211::1394::SOCKET'     # DHCP: was .104 / .107
LOG = []
METERS_SWAPPED = False            # --swap-meters: Keithley 2701 on the drain, Agilent on the gate (M8, 11/06)


def log(m):
    line = f'{datetime.now():%H:%M:%S} {m}'
    tqdm.write(line); sys.stdout.flush(); LOG.append(line)


QUIET = False                     # --quiet: no spoken announcement on success (failures are always announced)


def announce(text, fail=False):
    log(f'[announce] {text}')
    if QUIET and not fail:
        return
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


class Reconnecting:
    """network instrument that reopens its connection and retries once after a dropped link (Siglent / Keithley 2701 LAN)"""
    def __init__(self, rm, addr, timeout, **kw):
        self.rm, self.addr, self.timeout_ms, self.kw = rm, addr, timeout, kw
        self._open()

    def _open(self):
        self.r = self.rm.open_resource(self.addr, **self.kw); self.r.timeout = self.timeout_ms

    def _call(self, name, *a):
        for k in range(3):
            try:
                return getattr(self.r, name)(*a)
            except (ConnectionError, OSError, visa.errors.VisaIOError, visa.errors.InvalidSession) as e:
                timeout = isinstance(e, TimeoutError) or (isinstance(e, visa.errors.VisaIOError)
                                                          and e.error_code == visa.constants.StatusCode.error_timeout)
                if timeout or k == 2:            # a timeout is not a dropped link (flush() relies on it)
                    raise
                log(f'  {self.addr}: {type(e).__name__} ({e}) - reconnecting, retry {k + 1}/2')
                time.sleep(1.0 + 2 * k)
                try:
                    self.r.close()
                except Exception:
                    pass
                self._open()

    def query(self, m):
        return self._call('query', m)

    def write(self, m):
        return self._call('write', m)

    def read(self):
        return self._call('read')

    @property
    def timeout(self):
        return self.r.timeout

    @timeout.setter
    def timeout(self, v):
        self.timeout_ms = v; self.r.timeout = v


class Bench:
    def __init__(self, delay=0.9, rd=0.0, rs=0.0):
        rm = visa.ResourceManager()
        self.sig = Reconnecting(rm, SIGLENT_ADDR, 5000)
        self.rig = rm.open_resource('USB0::6833::3601::DP8L251900013::0::INSTR'); self.rig.timeout = 5000
        self.ag = rm.open_resource('USB0::2391::7175::MY53200916::0::INSTR'); self.ag.timeout = 10000
        self.ki = rm.open_resource('USB0::1510::8448::1243106::0::INSTR'); self.ki.timeout = 10000
        self.kg = Reconnecting(rm, K2701_ADDR, 10000, read_termination='\n', write_termination='\n')
        self.imeter = self.ki           # I_D meter: Keithley 2100 in both wirings
        self.vdd_off = 0.0              # --wiring rigol: VDD09 measured (2701) - Rigol CH2 setpoint
        self.delay, self.rd, self.rs = delay, rd, rs
        self.vs0, self.isign, self.g_off, self.drop = np.nan, -1.0, 0.0, 0.0
        self.comp, self.gate_lim = 0.0, False         # VDD09 compensation (V above VDD09_SET); gate at its 0 V floor
        self.dset = None
        self.last_i = 0.0
        self.vs_last = np.nan           # last VDD09 (source) reading on the 2701 (V)
        self.vdd_sp0 = np.nan           # Rigol CH2 setpoint giving VDD09_SET at zero current (power-up trim)

    # meters
    def meters(self):
        # device clear + *CLS on all meters: drop any reply left queued by an aborted run (11/06 00:58: a stale
        # Keithley 2100 reply came back as two readings joined by ';')
        for m in (self.ag, self.ki, self.kg):
            self.flush(m)
        self.ag.write('CONF:VOLT:DC 10'); self.ag.write('VOLT:DC:NPLC 1')
        self.ag.write('VOLT:DC:IMP:AUTO ON')   # >10 GOhm input on the 10 V range (default 10 MOhm), 11/08
        assert self.ag.query('VOLT:DC:IMP:AUTO?').strip() == '1', 'Agilent not in >10 GOhm mode'
        self.ki.write('CONF:CURR:DC 0.1'); self.ki.write('CURR:DC:NPLC 1'); self.ki.write('SAMP:COUN 1')
        self.kg.write(':INIT:CONT OFF'); self.kg.write(':TRIG:COUN 1'); self.kg.write(':SAMP:COUN 1')
        self.kg.write(":SENS:FUNC 'VOLT:DC'"); self.kg.write(':SENS:VOLT:DC:RANG 10')
        self.kg.write(f':SENS:VOLT:DC:NPLC {10 if WIRING == "rigol" else 1}'); self.kg.write(':FORM:ELEM READ')   # rigol: 2701 on VDD09 jitters +-10-20 mV at NPLC 1
        self.kg.write(':SENS:VOLT:DC:IDIV OFF'); self.kg.write(':SENS:VOLT:DC:AVER:STAT OFF')   # >10 GOhm input (no 10 MOhm divider); default filter (moving 10, 0.1 % window) smears small steps (11/08)
        time.sleep(0.5)
        assert self.kg.query(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF') and self.kg.query(':SENS:VOLT:DC:AVER:STAT?').strip() in ('0', 'OFF'), '2701 not in >10 GOhm / filter-off mode'

    def i_conf(self):
        """I_D meter (Keithley 2100): fixed 100 mA DC current range, NPLC 1"""
        self.ki.write('CONF:CURR:DC 0.1'); self.ki.write('CURR:DC:NPLC 1')

    def vd(self):
        return fnum((self.kg if METERS_SWAPPED else self.ag).query('READ?'))

    def vg(self):
        if WIRING == 'rigol':
            return float(self.sig.query(f'MEAS:VOLT? CH{GATE_CH}'))
        return fnum((self.ag if METERS_SWAPPED else self.kg).query('READ?'))

    # VDD09 (source/body): Siglent CH1 or Rigol CH2 (--wiring rigol, trimmed on the Keithley 2701 reading)
    def vdd_meas(self):
        if WIRING == 'rigol':
            return fnum(self.kg.query('READ?'))            # Keithley 2701 DCV on VDD09
        return float(self.sig.query(f'MEAS:VOLT? CH{VDD09_CH}'))

    def vdd_set(self, v, trim=True):
        """VDD09 to v (V). rigol: setpoint v - vdd_off, re-measured and trimmed to 1 mV (trim=False: one step)"""
        if WIRING != 'rigol':
            return self.s_set(VDD09_CH, v)
        v = min(max(float(v), 0.0), VDD09_MAX)
        for _ in range(4 if trim else 1):
            sp = self.r_set(VDD09_RCH, v - self.vdd_off, VDD09_MAX + 0.06)
            time.sleep(0.3); m = float(np.mean([self.vdd_meas() for _ in range(3)]))
            if m > VDD09_MAX + 0.02:
                raise Abort(f'VDD09 measured {m:.4f} V > {VDD09_MAX + 0.02:.2f} V (Rigol CH2 set {sp:.3f})')
            if sp > 0.05:
                self.vdd_off = m - sp
            self.vs_last = m
            if abs(m - v) <= VS_TOL:         # within the 2701 jitter
                break
        return v

    def vs_mean(self, n=2):
        """VDD09 (source) measured on the 2701, mean of n readings"""
        self.vs_last = float(np.mean([self.vdd_meas() for _ in range(n)]))
        return self.vs_last

    def vdd_back_to_zero_current(self):
        """compensation raised the VDD09 setpoint for the line drop: put it back to the zero-current value BEFORE
        anything that drops the current (row end, shutdown), else the chip source overshoots by |I| R"""
        if WIRING == 'rigol' and np.isfinite(self.vdd_sp0):
            sp = float(self.rig.query(f':SOUR{VDD09_RCH}:VOLT?'))
            if sp > self.vdd_sp0 + 0.0005:
                self.r_set(VDD09_RCH, self.vdd_sp0, VDD09_MAX + 0.06); time.sleep(0.3)

    def vdd_setpoint(self):
        """VDD09 target currently applied (V)"""
        if WIRING == 'rigol':
            return float(self.rig.query(f':SOUR{VDD09_RCH}:VOLT?')) + self.vdd_off
        return float(self.sig.query(f'CH{VDD09_CH}:VOLT?'))

    def iraw(self):
        return float(self._ki_read(1)[0])          # with the dropped-reply retry (11/09 baseline timeout)

    def flush(self, m):
        """*CLS, then read and discard queued replies (device clear is not supported over pyvisa-py USB)"""
        to = m.timeout; m.timeout = 300; k = 0
        try:
            m.write('*CLS')
            while k < 20:
                m.read(); k += 1
        except visa.errors.VisaIOError:
            pass
        finally:
            m.timeout = to
        if k:
            log(f'  flushed {k} stale replies from {m.resource_name}')

    def _ki_read(self, n):
        """Keithley 2100 READ? (n samples). Its USB link occasionally drops a reply that then arrives late (11/06
        00:58, 01:18): on a timeout or a malformed reply wait 3 s, flush, re-arm and retry, up to 3 attempts."""
        for attempt in (1, 2, 3):
            try:
                if getattr(self, '_ki_n', None) != n:
                    self.imeter.write(f'SAMP:COUN {n}'); self._ki_n = n
                r = self.imeter.query('READ?').strip()
                parts = r.split(',')
                x = np.array([float(v) for v in parts])         # '+1E-4+1E-4' (glued replies) -> ValueError
                if ';' in r or len(parts) != n:
                    raise ValueError(f'reply out of step: {r[:60]}')
                return x
            except (visa.errors.VisaIOError, ValueError) as e:
                if attempt == 3:
                    raise
                log(f'  I_D meter read failed ({str(e)[:70]}), waiting, flushing, retry {attempt}/2')
                time.sleep(3.0)
                self.flush(self.imeter)
                self.i_conf()
                self._ki_n = None

    def i(self, n=1):
        if n == 1:
            x = self.isign * self._ki_read(1)
        else:
            x = self.isign * self._ki_read(n)
        if np.any(np.abs(x) > I_ABORT):
            raise Abort(f'|I_D| {np.abs(x).max()*1e3:.2f} mA > {I_ABORT*1e3:.0f} mA')
        return x if n > 1 else float(x[0])

    # supplies
    def s_set(self, ch, v):
        v = round(min(max(float(v), 0.0), VDD09_MAX if ch == VDD09_CH else 0.92), 2)
        self.sig.write(f'CH{ch}:VOLT {v:.2f}')
        back = float(self.sig.query(f'CH{ch}:VOLT?'))
        if abs(back - v) > 0.006:
            raise Abort(f'Siglent CH{ch} reads {back}, sent {v:.2f}')
        if WIRING == 'rigol' and ch == GATE_CH:      # no gate meter: wait for the (laggy, 10 mV) Siglent readback
            self.wait_for(self.vg, v, 0.012, 30)
        return v

    def r_set(self, ch, v, cap):
        v = round(min(max(float(v), 0.0), cap), 3)
        self.rig.write(f':SOUR{ch}:VOLT {v:.3f}')
        back = float(self.rig.query(f':SOUR{ch}:VOLT?'))
        if abs(back - v) > 0.0015:
            raise Abort(f'Rigol CH{ch} reads {back}, sent {v:.3f}')
        return v

    def d_set(self, v):
        """drain (Rigol CH1): never above VDD09 / V_S0 / 0.9 V"""
        cap = VSET_MAX_N if POL == 'nmos' else min(V_MAX, VDD09_SET, self.vs0 if np.isfinite(self.vs0) else V_MAX)
        self.dset = self.r_set(DRAIN_CH, v, cap)
        return self.dset

    def r_arm(self, ch, cc, ovp, ocp):
        self.rig.write(f':SOUR{ch}:CURR {cc:.4f}')
        self.rig.write(f':OUTP:OVP:VAL CH{ch},{ovp:.3f}'); self.rig.write(f':OUTP:OVP CH{ch},ON')
        self.rig.write(f':OUTP:OCP:VAL CH{ch},{ocp:.4f}'); self.rig.write(f':OUTP:OCP CH{ch},ON')
        self.rig.write(f':OUTP:OCP:CLEAR CH{ch}'); self.rig.write(f':OUTP:OVP:CLEAR CH{ch}')
        time.sleep(0.2)
        got = (float(self.rig.query(f':SOUR{ch}:CURR?')), float(self.rig.query(f':OUTP:OVP:VAL? CH{ch}')),
               float(self.rig.query(f':OUTP:OCP:VAL? CH{ch}')))
        if abs(got[0] - cc) > 1e-4 or abs(got[1] - ovp) > 1e-3 or abs(got[2] - ocp) > 1e-4 or \
           self.rig.query(f':OUTP:OVP? CH{ch}').strip() != 'ON' or self.rig.query(f':OUTP:OCP? CH{ch}').strip() != 'ON':
            raise Abort(f'Rigol CH{ch} protection not armed: {got}')
        log(f'Rigol CH{ch}: CC {cc*1e3:.0f} mA, OVP {ovp:.2f} V, OCP {ocp*1e3:.0f} mA')

    def r_meas(self, ch):
        return float(self.rig.query(f':MEAS:VOLT? CH{ch}')), float(self.rig.query(f':MEAS:CURR? CH{ch}'))

    def settle(self, meter, t_min=None, dv=0.001, timeout=10):
        time.sleep(self.delay if t_min is None else t_min)
        prev, t0 = meter(), time.time()
        while time.time() - t0 < timeout:
            time.sleep(0.2); v = meter()
            if abs(v - prev) < dv:
                return v
            prev = v
        return v

    def wait_for(self, meter, target, tol, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = meter()
            if abs(v - target) < tol:
                return v
            time.sleep(0.1)
        return v

    def vs_chip(self, i):
        """pMOS source at the chip: V_S0 + VDD09 compensation - |I| R_s"""
        return self.vs0 + self.comp - abs(i) * self.rs

    def comp_update(self, i):
        """--vdd09-comp: VDD09 setpoint 0.9 V + |I| R_s (10 mV Siglent steps, <= VDD09_MAX); returns True if changed"""
        if not (VDD09_COMP and POL == 'pmos' and self.rs > 0):
            return False
        nd = 3 if WIRING == 'rigol' else 2
        new = round(min(VDD09_SET + abs(i) * self.rs, VDD09_MAX), nd)
        if abs(new - (VDD09_SET + self.comp)) < (0.0015 if WIRING == 'rigol' else 0.005):
            return False
        self.vdd_set(new); time.sleep(0.4)
        self.comp = round(new - VDD09_SET, nd)
        return True

    def comp_reset(self):
        """VDD09 back to VDD09_SET before anything that can drop the current (row start, shutdown)"""
        if self.comp > 0:
            self.vdd_set(VDD09_SET); time.sleep(0.4); self.comp = 0.0

    def guard(self, where):
        d, g = self.vd(), self.vg()
        # nMOS: the Agilent sees V_DS + |I|(R_d + R_s) when V_DS is held at the transistor
        if d > V_MAX + 0.02 + (self.last_i * (self.rd + self.rs) if POL == 'nmos' else 0.0) or (POL == 'pmos' and d > VDD09_SET + 0.03):
            raise Abort(f'{where}: drain {d:.3f} V above VDD09 {VDD09_SET} V (drain-body diode) / limit')
        if g > 0.92:
            raise Abort(f'{where}: gate {g:.3f} V above 0.92 V')
        for ch in (1, 2):
            if self.rig.query(f':OUTP:OCP:QUES? CH{ch}').strip() == 'YES' or \
               self.rig.query(f':OUTP:OVP:QUES? CH{ch}').strip() == 'YES':
                raise Abort(f'{where}: Rigol CH{ch} protection tripped')
        if WIRING == 'rigol':
            if self.rig.query(f':OUTP:MODE? CH{VDD09_RCH}').strip() == 'CC':
                raise Abort(f'{where}: Rigol CH{VDD09_RCH} (VDD09) in constant-current mode')
            if self.rig.query(f':OUTP? CH{VDD09_RCH}').strip() == 'ON':
                m = self.vdd_meas()
                if m > VDD09_MAX + 0.02:                           # re-read: single-reading jitter
                    m = float(np.mean([self.vdd_meas() for _ in range(3)]))
                if m > VDD09_MAX + 0.02:
                    raise Abort(f'{where}: VDD09 measured {m:.4f} V above {VDD09_MAX + 0.02:.2f} V')
                if g - m > GATE_LEAD_MAX:                          # gate-pad ESD diode to VDD09
                    m = float(np.mean([self.vdd_meas() for _ in range(3)])); g = self.vg()
                    if g - m > GATE_LEAD_MAX:
                        raise Abort(f'{where}: gate {g:.3f} V is {1e3*(g - m):.0f} mV above VDD09 {m:.3f} V (ESD diode)')
            return d, g
        st = int(self.sig.query('SYST:STAT?'), 16)
        if st & 1:
            raise Abort(f'{where}: Siglent CH1 (VDD09) in constant-current mode')
        if VDD18_SET > 0.6:
            i18 = self.r_meas(VDD18_CH)[1]
            if i18 >= VDD18_IABORT:
                time.sleep(0.5); i18 = self.r_meas(VDD18_CH)[1]
                if i18 >= VDD18_IABORT:
                    raise Abort(f'{where}: VDD18 draws {i18*1e3:.1f} mA')
        return d, g

    # power sequencing
    def power_up(self):
        if WIRING == 'rigol':
            return self.power_up_rigol()
        st = int(self.sig.query('SYST:STAT?'), 16)
        if st >> 4 & 1 or st >> 5 & 1 or (st >> 2) & 3 != 1:
            raise SystemExit(f'Siglent outputs on or not independent (STAT {st:#x}) - not starting')
        if any(self.rig.query(f':OUTP? CH{c}').strip() == 'ON' for c in (1, 2)):
            raise SystemExit('Rigol output on - not starting')
        self.r_set(DRAIN_CH, 0.0, V_MAX); self.r_arm(DRAIN_CH, DRAIN_CC, DRAIN_OVP, DRAIN_OCP)
        self.r_set(VDD18_CH, 0.1, VDD18_SET); self.r_arm(VDD18_CH, 0.005, round(min(VDD18_SET + 0.25, 2.05), 3), 0.010)
        self.s_set(GATE_CH, 0.0); self.s_set(VDD09_CH, 0.0)
        self.sig.write(f'CH{GATE_CH}:CURR 0.01'); self.sig.write(f'CH{VDD09_CH}:CURR {VDD09_CC:.2f}')
        if abs(float(self.sig.query(f'CH{VDD09_CH}:CURR?')) - VDD09_CC) > 1e-3:
            raise Abort('Siglent VDD09 CC not set')
        self.sig.write(f'OUTP CH{GATE_CH},ON'); time.sleep(0.3)
        self.sig.write(f'OUTP CH{VDD09_CH},ON'); time.sleep(0.3)
        for v in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, VDD09_SET]:
            if POL == 'pmos':                                   # pMOS: gate >= source keeps it off
                self.s_set(GATE_CH, min(v + 0.01, 0.92)); g = self.settle(self.vg, 0.6)
                if g < v - 0.02:
                    raise Abort(f'gate {g:.3f} V did not follow to {v + 0.01:.2f} V')
            elif abs(self.vg()) > 0.05:                          # nMOS: gate held at 0 V (off)
                raise Abort(f'gate {self.vg():.3f} V follows VDD09 - wiring not as expected')
            self.s_set(VDD09_CH, v); time.sleep(0.8)
            d = self.vd()
            if d > 0.3:
                raise Abort(f'drain follows VDD09 ({d:.3f} V) - device on or wiring not as expected')
        log(f'VDD09 (Siglent CH1) at {VDD09_SET} V ' + ('with the gate tracking above it' if POL == 'pmos' else
            'with the gate at 0 V') + f'; floating drain {self.vd()*1e3:.1f} mV, gate {self.vg()*1e3:.1f} mV')
        self.rig.write(f':OUTP CH{VDD18_CH},ON')
        for v in np.round(np.arange(0.1, VDD18_SET, 0.05), 3).tolist() + [VDD18_SET]:
            self.r_set(VDD18_CH, v, VDD18_SET); time.sleep(0.4)
            iv = self.r_meas(VDD18_CH)
            if iv[1] >= VDD18_IABORT:                       # re-read: decap charging spikes on each step
                time.sleep(1.0); iv = self.r_meas(VDD18_CH)
                if iv[1] >= VDD18_IABORT:
                    raise Abort(f'VDD18 draws {iv[1]*1e3:.1f} mA at setpoint {v:.3f} V (readback {iv[0]:.3f} V)')
            if VDD18_SET > 0.6:
                log(f'  VDD18 set {v:.3f}: readback {iv[0]:.3f} V, {iv[1]*1e3:.1f} mA, drain {self.vd()*1e3:.1f} mV, '
                    f'gate {self.vg()*1e3:.1f} mV, VDD09 CC flag {int(self.sig.query("SYST:STAT?"), 16) & 1}')
        log(f'VDD18 (Rigol CH2) readback {self.r_meas(VDD18_CH)}')
        self.rig.write(f':OUTP CH{DRAIN_CH},ON'); time.sleep(0.3)
        self.d_set(0.10); d = self.settle(self.vd, 0.8)
        log(f'Rigol CH1 0.10 V: drain {d:.4f} V, I {self.iraw()*1e6:.2f} uA')
        if abs(d - 0.10) > 0.03:
            raise Abort(f'drain {d:.3f} V does not follow Rigol CH1 - wiring not as expected')
        if POL == 'pmos':
            for v in (0.3, 0.5, 0.7, 0.85):
                self.d_set(v); self.settle(self.vd, 0.5)
        else:
            self.d_set(0.0); self.wait_for(self.vd, 0.0, 0.01, 10)
        self.guard('power-up')

    def power_up_rigol(self):
        """--wiring rigol: gate (Siglent CH2) tracks 10 mV above VDD09 (Rigol CH2, measured by the 2701) on the way
        up, then the drain (Rigol CH1) comes on at 0.10 V. Siglent CH1 is not touched."""
        st = int(self.sig.query('SYST:STAT?'), 16)
        if st >> 5 & 1 or (st >> 2) & 3 != 1:
            raise SystemExit(f'Siglent CH2 (gate) on or not independent (STAT {st:#x}) - not starting')
        if any(self.rig.query(f':OUTP? CH{c}').strip() == 'ON' for c in (DRAIN_CH, VDD09_RCH)):
            raise SystemExit('Rigol output on - not starting')
        self.r_set(DRAIN_CH, 0.0, V_MAX); self.r_arm(DRAIN_CH, DRAIN_CC, DRAIN_OVP, DRAIN_OCP)
        self.r_set(VDD09_RCH, 0.0, V_MAX)
        self.r_arm(VDD09_RCH, VDD09_CC, round(VDD09_MAX + 0.12, 2), round(VDD09_CC + 0.005, 3))
        self.s_set(GATE_CH, 0.0); self.sig.write(f'CH{GATE_CH}:CURR 0.01')
        self.sig.write(f'OUTP CH{GATE_CH},ON'); time.sleep(0.3)
        log(f'baseline VDD09 (2701) {self.vdd_meas()*1e3:.1f} mV')
        self.rig.write(f':OUTP CH{VDD09_RCH},ON'); time.sleep(0.3)
        # VDD09 and the gate up together in RAMP_STEP steps: VDD09 first (gate lags by <= one step: pMOS barely on,
        # drain off), then the gate to the MEASURED VDD09 + GATE_LEAD (ESD diode gate pad -> VDD09 never forward)
        for v in list(np.round(np.arange(RAMP_STEP, VDD09_SET - 1e-9, RAMP_STEP), 3)) + [VDD09_SET]:
            last = v == VDD09_SET
            self.vdd_set(v, trim=last); m = self.vs_last
            if POL == 'pmos':
                g = self.vg()
                if g - m > GATE_LEAD_MAX:
                    raise Abort(f'gate {g:.3f} V leads VDD09 {m:.3f} V by more than {GATE_LEAD_MAX} V at power-up')
                self.s_set(GATE_CH, min(m + GATE_LEAD, 0.92)); g = self.vg()
                if g < m - 0.02:
                    raise Abort(f'gate {g:.3f} V did not follow VDD09 {m:.3f} V')
            elif abs(self.vg()) > 0.05:
                raise Abort(f'gate {self.vg():.3f} V follows VDD09 - wiring not as expected')
            iv = self.r_meas(VDD09_RCH); d = self.vd()
            if last or abs(v * 10 - round(v * 10)) < 1e-6:     # log every 0.1 V
                log(f'  VDD09 target {v:.2f}: 2701 {m:.4f} V, Rigol CH2 set {float(self.rig.query(f":SOUR{VDD09_RCH}:VOLT?")):.3f} '
                    f'readback {iv[0]:.3f} V {iv[1]*1e3:.1f} mA, gate {self.vg():.2f} V, drain {d*1e3:.1f} mV')
            if abs(m - v) > 0.08:
                raise Abort(f'VDD09 measured {m:.3f} V does not follow the Rigol CH2 target {v:.2f} V - wiring?')
            if d > 0.3:
                raise Abort(f'drain follows VDD09 ({d:.3f} V) - device on or wiring not as expected')
        self.vdd_sp0 = float(self.rig.query(f':SOUR{VDD09_RCH}:VOLT?'))
        log(f'VDD09 (Rigol CH2) at {self.vdd_meas():.4f} V (offset meas - set {self.vdd_off*1e3:+.1f} mV), gate '
            f'{self.vg():.2f} V; floating drain {self.vd()*1e3:.1f} mV')
        self.rig.write(f':OUTP CH{DRAIN_CH},ON'); time.sleep(0.3)
        self.d_set(0.10); d = self.settle(self.vd, 0.8)
        log(f'Rigol CH1 0.10 V: drain {d:.4f} V, I {self.iraw()*1e6:.2f} uA')
        if abs(d - 0.10) > 0.03:
            raise Abort(f'drain {d:.3f} V does not follow Rigol CH1 - wiring not as expected')
        if POL == 'pmos':
            for v in (0.3, 0.5, 0.7, 0.85):
                self.d_set(v); self.settle(self.vd, 0.5)
        else:
            self.d_set(0.0); self.wait_for(self.vd, 0.0, 0.01, 10)
        self.guard('power-up')

    def shutdown_rigol(self):
        """--wiring rigol: gate high -> drain 0 + off -> VDD09 down with the gate following -> gate 0 + off"""
        def t(f, w):
            try:
                f()
            except Exception as e:
                log(f'off ({w}): {e}')
        if POL == 'pmos':
            try:
                self.vdd_back_to_zero_current()
                self.comp_reset()
            except Exception as e:
                log(f'off (VDD09 compensation reset): {e}')
            try:
                vdd = self.vdd_meas()
            except Exception:
                vdd = 0.0
            t(lambda: self.sig.write(f'CH{GATE_CH}:VOLT {min(round(vdd + 0.01, 2), 0.92):.2f}'), 'gate high'); time.sleep(1.0)
        t(lambda: self.rig.write(f':SOUR{DRAIN_CH}:VOLT 0.000'), 'drain 0')
        try:
            d = self.wait_for(self.vd, 0.0, 0.05, 15); log(f'  drain discharged to {d*1e3:.0f} mV')
        except Exception as e:
            log(f'off (drain wait): {e}')
        if POL == 'nmos':
            t(lambda: self.sig.write(f'CH{GATE_CH}:VOLT 0.00'), 'gate 0'); time.sleep(0.5)
        t(lambda: self.rig.write(f':OUTP CH{DRAIN_CH},OFF'), 'drain off')
        try:
            # down in RAMP_STEP steps, GATE FIRST: the gate (can't sink, falls slowly) is lowered to the next VDD09
            # level and waited for, then VDD09 follows -> the gate never leads VDD09 (ESD diode gate pad -> VDD09)
            sp = float(self.rig.query(f':SOUR{VDD09_RCH}:VOLT?'))
            off = self.vdd_off if abs(self.vdd_off) < 0.15 else 0.0
            for x in list(np.round(np.arange(sp - RAMP_STEP, 0.0, -RAMP_STEP), 3)) + [0.0]:
                lvl = max(x + off, 0.0) if x > 0 else 0.0                 # expected VDD09 at the next step
                if POL == 'pmos':
                    self.sig.write(f'CH{GATE_CH}:VOLT {min(round(lvl + GATE_LEAD, 2), 0.92):.2f}')
                    g = self.wait_for(self.vg, lvl + GATE_LEAD, 0.02, 20)
                    if g > lvl + GATE_LEAD_MAX:
                        log(f'  WARNING shutdown: gate stuck at {g:.3f} V, VDD09 going to {lvl:.3f} V')
                self.rig.write(f':SOUR{VDD09_RCH}:VOLT {x:.3f}'); time.sleep(0.3)
                t0 = time.time()
                while self.r_meas(VDD09_RCH)[0] > x + max(off, 0.0) + 0.06 and time.time() - t0 < 10:
                    time.sleep(0.2)                                       # VDD09 follows before the next gate step
            time.sleep(0.3)
            self.rig.write(f':OUTP CH{VDD09_RCH},OFF')
        except Exception as e:
            log(f'off (VDD09): {e}')
        t(lambda: self.sig.write(f'CH{GATE_CH}:VOLT 0.00'), 'gate 0')
        t(lambda: self.sig.write(f'OUTP CH{GATE_CH},OFF'), 'gate off')
        log('all off (wiring rigol): drain 0 + Rigol CH1 off, VDD09 (Rigol CH2) down ' +
            ('with gate following' if POL == 'pmos' else '') + ' + off, gate (Siglent CH2) 0 + off; Siglent CH1 untouched')

    def shutdown(self):
        if WIRING == 'rigol':
            return self.shutdown_rigol()
        if POL == 'nmos':
            return self.shutdown_nmos()
        try:
            self.comp_reset()
        except Exception as e:
            log(f'off (VDD09 compensation reset): {e}')
        def t(f, w):
            try:
                f()
            except Exception as e:
                log(f'off ({w}): {e}')
        # gate high = VDD09 setpoint + 10 mV (never 0.9 V while VDD09 is still low: early abort / unexpected wiring)
        try:
            vdd = float(self.sig.query(f'CH{VDD09_CH}:VOLT?'))
        except Exception:
            vdd = 0.0
        t(lambda: self.sig.write(f'CH{GATE_CH}:VOLT {min(round(vdd + 0.01, 2), 0.92):.2f}'), 'gate high'); time.sleep(1.0)
        t(lambda: self.rig.write(f':SOUR{DRAIN_CH}:VOLT 0.000'), 'drain 0')
        try:
            d = self.wait_for(self.vd, 0.0, 0.05, 15); log(f'  drain discharged to {d*1e3:.0f} mV')
        except Exception as e:
            log(f'off (drain wait): {e}')
        t(lambda: self.rig.write(f':OUTP CH{DRAIN_CH},OFF'), 'drain off')
        try:
            if self.rig.query(f':OUTP? CH{VDD18_CH}').strip() == 'ON':
                v = float(self.rig.query(f':SOUR{VDD18_CH}:VOLT?'))
                for x in np.round(np.arange(v, 0.05, -0.1), 3)[1:]:
                    self.rig.write(f':SOUR{VDD18_CH}:VOLT {x:.3f}'); time.sleep(0.3)
            self.rig.write(f':OUTP CH{VDD18_CH},OFF')
        except Exception as e:
            log(f'off (VDD18): {e}')
        try:
            v = float(self.sig.query(f'CH{VDD09_CH}:VOLT?'))
            for x in np.round(np.arange(v, 0.05, -0.1), 2)[1:]:
                t0 = time.time()
                while self.vd() > x + 0.3 and time.time() - t0 < 10:
                    time.sleep(0.2)
                self.sig.write(f'CH{VDD09_CH}:VOLT {x:.2f}'); time.sleep(0.4)
                self.sig.write(f'CH{GATE_CH}:VOLT {min(x + 0.01, 0.92):.2f}')
            self.sig.write(f'CH{VDD09_CH}:VOLT 0.00'); time.sleep(0.5)
            self.sig.write(f'OUTP CH{VDD09_CH},OFF')
        except Exception as e:
            log(f'off (VDD09): {e}')
        t(lambda: self.sig.write(f'CH{GATE_CH}:VOLT 0.00'), 'gate 0')
        t(lambda: self.sig.write(f'OUTP CH{GATE_CH},OFF'), 'gate off')
        log('all off: gate high, drain discharged + Rigol CH1 off, VDD18 off, VDD09 down with gate following, gate off')

    def shutdown_nmos(self):
        """nMOS: drain 0 (Rigol pulls it down), gate 0, bias outputs off, VDD18 down/off, VDD09 down/off"""
        def t(f, w):
            try:
                f()
            except Exception as e:
                log(f'off ({w}): {e}')
        t(lambda: self.rig.write(f':SOUR{DRAIN_CH}:VOLT 0.000'), 'drain 0')
        try:
            d = self.wait_for(self.vd, 0.0, 0.02, 15); log(f'  drain at {d*1e3:.0f} mV')
        except Exception as e:
            log(f'off (drain wait): {e}')
        t(lambda: self.sig.write(f'CH{GATE_CH}:VOLT 0.00'), 'gate 0'); time.sleep(0.5)
        t(lambda: self.rig.write(f':OUTP CH{DRAIN_CH},OFF'), 'drain off')
        t(lambda: self.sig.write(f'OUTP CH{GATE_CH},OFF'), 'gate off')
        try:
            if self.rig.query(f':OUTP? CH{VDD18_CH}').strip() == 'ON':
                v = float(self.rig.query(f':SOUR{VDD18_CH}:VOLT?'))
                for x in np.round(np.arange(v, 0.05, -0.1), 3)[1:]:
                    self.rig.write(f':SOUR{VDD18_CH}:VOLT {x:.3f}'); time.sleep(0.3)
            self.rig.write(f':OUTP CH{VDD18_CH},OFF')
        except Exception as e:
            log(f'off (VDD18): {e}')
        try:
            v = float(self.sig.query(f'CH{VDD09_CH}:VOLT?'))
            for x in np.round(np.arange(v, 0.05, -0.1), 2)[1:]:
                self.sig.write(f'CH{VDD09_CH}:VOLT {x:.2f}'); time.sleep(0.3)
            self.sig.write(f'CH{VDD09_CH}:VOLT 0.00'); time.sleep(0.3)
            self.sig.write(f'OUTP CH{VDD09_CH},OFF')
        except Exception as e:
            log(f'off (VDD09): {e}')
        log('all off: drain 0 + Rigol CH1 off, gate 0 + off, VDD18 off, VDD09 off')

    def check_nmos(self, gates=(0.3, 0.5, 0.7, 0.9)):
        """off current at V_DS 0.1 V, then the gate ramp must turn the device on; sets the Keithley sign"""
        self.d_set(0.10); d = self.settle(self.vd, 0.6); i_off = self.iraw()
        self.guard('nMOS off check')
        log(f'nMOS off: drain {d:.4f} V, gate {self.vg()*1e3:.1f} mV, I {i_off*1e6:.3f} uA')
        if abs(i_off) > 200e-6:
            raise Abort(f'off current {i_off*1e6:.1f} uA at V_GS 0 - drain-source short?')
        rows = []
        for g in sorted(x for x in gates if x > 0):
            self.s_set(GATE_CH, g); vg = self.settle(self.vg, 0.6); d = self.vd(); i = self.iraw()
            if abs(i) > I_ABORT:
                raise Abort(f'{i*1e3:.2f} mA in the turn-on check')
            self.guard(f'turn-on {g}')
            rows.append((g, vg, d, i))
            log(f'  V_G set {g:.2f}: gate {vg:.3f} V, drain {d:.4f} V, I {i*1e6:9.2f} uA')
        ion = rows[-1][3]
        if abs(ion) < 50e-6 or abs(ion) < 10 * abs(i_off):
            raise Abort(f'no turn-on: I(V_G {rows[-1][0]}) {ion*1e6:.1f} uA vs I(0) {i_off*1e6:.2f} uA')
        self.isign = float(np.sign(ion))
        self.g_off = float(np.median([r[0] - r[1] for r in rows]))
        log(f'nMOS alive: I_on {abs(ion)*1e3:.3f} mA, I_off {abs(i_off)*1e6:.3f} uA, Keithley sign {self.isign:+.0f}, '
            f'gate offset {self.g_off*1e3:+.1f} mV')
        self.d_set(0.0); self.wait_for(self.vd, 0.0, 0.01, 10)
        self.s_set(GATE_CH, 0.0); self.wait_for(self.vg, 0.0, 0.01, 30)

    def check_pmos(self, gates=(0.91, 0.7, 0.5, 0.3, 0.0)):
        """alive check (--check): off current with the gate high at V_SD ~0.8 V, then turn-on at V_SD ~0.1 V"""
        self.d_set(0.10); d = self.settle(self.vd, 0.8); i_off = self.iraw()
        self.guard('pMOS off check')
        log(f'pMOS off: drain {d:.4f} V, gate {self.vg():.3f} V, I {i_off*1e6:.3f} uA')
        if abs(i_off) > 200e-6:
            raise Abort(f'off current {i_off*1e6:.1f} uA with the gate high - leak / damaged device?')
        self.d_set(0.80); self.settle(self.vd, 0.8)
        rows = []
        for g in sorted(gates, reverse=True):
            self.s_set(GATE_CH, g)
            if self.vg() > g + 0.02:
                self.wait_for(self.vg, g, 0.01, 30)              # gate supply cannot sink: wait for it to fall
            vg = self.settle(self.vg, 0.6); d = self.vd(); i = self.iraw()
            if abs(i) > I_ABORT:
                raise Abort(f'{i*1e3:.2f} mA in the turn-on check')
            self.guard(f'turn-on {g}')
            rows.append((g, vg, d, i))
            extra = (f', VDD09 {self.vdd_meas():.4f} V, Rigol CH2 I {self.r_meas(VDD09_RCH)[1]*1e3:.2f} mA'
                     if WIRING == 'rigol' else '')
            log(f'  V_G set {g:.2f}: gate {vg:.3f} V, drain {d:.4f} V, I {i*1e6:9.2f} uA{extra}')
        ion = rows[-1][3]
        if abs(ion) < 50e-6 or abs(ion) < 10 * abs(i_off):
            raise Abort(f'no turn-on: I(V_G 0) {ion*1e6:.1f} uA vs I(off) {i_off*1e6:.2f} uA')
        log(f'pMOS alive: I_on {abs(ion)*1e3:.3f} mA at V_SD ~{VDD09_SET - rows[-1][2]:.2f} V, I_off '
            f'{abs(i_off)*1e6:.3f} uA at V_SD ~0.8 V')
        return rows

    # V_S0 and biasing
    def measure_vs0(self):
        self.s_set(GATE_CH, 0.0); self.wait_for(self.vg, 0.0, 0.01, 30)
        rows = []
        for v in np.round(np.arange(0.80, 0.9001, 0.02), 2):
            self.r_set(DRAIN_CH, v, V_MAX); d = self.settle(self.vd, 0.6); i = self.iraw()
            self.guard(f'V_S0 drain {v}')
            rows.append((v, d, i))
            extra = f', VDD09 {self.vdd_meas():.4f} V' if WIRING == 'rigol' else ''
            log(f'  V_S0 scan: drain set {v:.2f} meas {d:.4f} V, I {i*1e6:9.2f} uA{extra}')
        rows = np.array(rows)
        self.isign = float(np.sign(rows[0, 2])) or -1.0       # drain below V_S: normal S->D conduction -> positive
        In = self.isign * rows[:, 2]
        ok = In > 2e-6
        if ok.sum() < 2:
            raise Abort('V_S0: fewer than 2 conducting points')
        a1, a0 = np.polyfit(rows[ok, 1], In[ok], 1)
        self.vs0 = float(-a0 / a1)
        log(f'V_S0 = {self.vs0:.4f} V (VDD09 at the chip, zero current; VDD09 target {VDD09_SET}), on-resistance '
            f'{abs(1/a1):.1f} ohm, Keithley sign {self.isign:+.0f}')
        if not 0.85 < self.vs0 < 0.93:
            raise Abort(f'V_S0 {self.vs0:.3f} V implausible')
        return rows

    def set_gate(self, vsg, i_now=0.0):
        raw = (vsg + abs(i_now) * self.rs) if POL == 'nmos' else self.vs_chip(i_now) - vsg
        self.gate_lim = POL == 'pmos' and raw < -0.002
        target = max(raw, 0.0)
        def go(vset):
            v = self.s_set(GATE_CH, vset)
            if self.vg() > target + 0.02:
                self.wait_for(self.vg, target, 0.005, 30)          # falling: no sink on the gate, wait
            return v, self.settle(self.vg)
        v, g = go(target + self.g_off)
        for _ in range(MAX_ITER):
            if abs(g - target) <= VGS_TOL / 2 or (g > target and abs(g - target) <= VGS_TOL):
                break
            new = round(min(max(v + target - g, 0.0), 0.92), 2)
            if new == v:
                break
            v, g = go(new)
        self.g_off = v - g
        return g

    # --comp / --no-comp (pMOS, --wiring rigol)
    def gate_to(self, target, servo):
        """gate (Siglent CH2) to target (V); servo=True corrects the setpoint until the readback matches (10 mV res)"""
        target = min(max(float(target), 0.0), 0.92)
        v = self.s_set(GATE_CH, target)
        if self.vg() > target + 0.02:
            self.wait_for(self.vg, target, 0.005, 30)          # falling: the gate supply cannot sink
        g = self.settle(self.vg, 0.3)
        for _ in range(3 if servo else 0):
            if abs(g - target) <= 0.006:
                break
            new = round(min(max(v + target - g, 0.0), 0.92), 2)
            if new == v:
                break
            v = self.s_set(GATE_CH, new); g = self.settle(self.vg, 0.3)
        self.gate_lim = abs(g - target) > 0.015
        return g

    def servo_drain(self, tgt):
        """drain (Rigol CH1) setpoint corrected until the Agilent reads tgt (V). Returns vd, i, setpoint, n"""
        tgt = max(tgt, 0.0)
        cap = min(V_MAX, VDD09_SET, self.vs0 if np.isfinite(self.vs0) else V_MAX)
        v = self.d_set(tgt + self.drop)
        d = self.settle(self.vd); i = self.i()
        n = 0
        for n in range(1, MAX_ITER + 1):
            err = tgt - d
            if abs(err) <= VDS_TOL:
                break
            new = round(min(max(v + err, 0.0), cap), 3)
            if abs(new - v) < 0.0005 and abs(err) > 0.0006:   # sub-mV error: one Rigol LSB toward the target
                new = round(min(max(v + np.sign(err) * 0.001, 0.0), cap), 3)
            if abs(new - v) < 0.0005:
                break
            v = self.d_set(new); d = self.settle(self.vd); i = self.i()
        self.drop = v - d
        return d, i, v, n

    def point_comp(self, vsd):
        """with compensation: VDD09 trimmed so the 2701 reads VDD09_SET, drain so the Agilent reads V_S(meas) - V_SD;
        repeated because the drain current moves V_S (line drop). Returns vd, i, drain setpoint, n_iter, missed"""
        d = i = v = np.nan; n = 0
        for k in range(4):
            self.vdd_set(VDD09_SET)
            d, i, v, m = self.servo_drain(self.vs_last - vsd); n += m
            vs = self.vs_mean(2)
            if abs(vs - VDD09_SET) <= VS_TOL and abs((vs - d) - vsd) <= VDS_TOL + 0.001:
                return d, i, v, n, False
        return d, i, v, n, abs(self.vs_last - VDD09_SET) > VDS_LIM_TOL or abs((self.vs_last - d) - vsd) > VDS_LIM_TOL

    def supply_check(self):
        """pMOS held off (gate above VDD09): does each meter follow its own supply and only that one?
        drain (Rigol CH1 -> Agilent) and VDD09 (Rigol CH2 -> 2701), with Rigol readbacks and I_D (2100)"""
        rows, bad = [], []
        def rec(what, v_set):
            time.sleep(0.3)
            d = self.settle(self.vd, 0.6); vs = self.vs_mean(3); i = self.iraw()
            (v1, i1), (v2, i2) = self.r_meas(DRAIN_CH), self.r_meas(VDD09_RCH)
            sp1, sp2 = float(self.rig.query(f':SOUR{DRAIN_CH}:VOLT?')), float(self.rig.query(f':SOUR{VDD09_RCH}:VOLT?'))
            rows.append((sp1, v1, i1, d, sp2, v2, i2, vs, self.vg(), i))
            log(f'  {what} {v_set:.3f}: drain set {sp1:.3f} rb {v1:.4f} V {i1*1e3:.2f} mA, Agilent {d:.4f} V | '
                f'VDD09 set {sp2:.3f} rb {v2:.4f} V {i2*1e3:.2f} mA, 2701 {vs:.4f} V | gate {self.vg():.2f} V, I_D {i*1e6:.2f} uA')
            return d, vs, i
        log('supply check: drain scan (VDD09 fixed, gate above VDD09 = pMOS off)')
        vs_ref = None
        for v in (0.85, 0.70, 0.50, 0.30, 0.10):
            self.d_set(v)
            d, vs, i = rec('drain set', v)
            vs_ref = vs if vs_ref is None else vs_ref
            if abs(d - v) > 0.03:
                bad.append(f'Agilent {d:.3f} V does not follow the drain setpoint {v:.2f} V')
            if abs(vs - vs_ref) > 0.010:
                bad.append(f'2701 (VDD09) moved {1e3*(vs - vs_ref):+.0f} mV with the drain at {v:.2f} V')
            if abs(i) > 5e-6:
                bad.append(f'I_D {i*1e6:.1f} uA with the pMOS off at drain {v:.2f} V')
        log('supply check: VDD09 scan (drain fixed at 0.10 V, gate VDD09 + 10 mV, lowered first: ESD diode)')
        d_ref = rows[-1][3]
        for dv in (0.0, 0.10, 0.20):
            sp = round(self.vdd_sp0 - dv, 3)
            self.s_set(GATE_CH, min(VDD09_SET - dv + GATE_LEAD, 0.92))
            self.wait_for(self.vg, VDD09_SET - dv + GATE_LEAD, 0.012, 20)
            self.r_set(VDD09_RCH, sp, VDD09_MAX + 0.06); time.sleep(0.5)
            d, vs, i = rec('VDD09 step -', dv)
            if abs((VDD09_SET - dv) - vs) > 0.02:
                bad.append(f'2701 {vs:.3f} V does not follow the VDD09 step to {VDD09_SET - dv:.2f} V')
            if abs(d - d_ref) > 0.010:
                bad.append(f'Agilent (drain) moved {1e3*(d - d_ref):+.0f} mV with VDD09 at {VDD09_SET - dv:.2f} V')
        self.vdd_set(VDD09_SET); self.s_set(GATE_CH, min(self.vs_last + GATE_LEAD, 0.92))   # VDD09 up first, then the gate
        r = np.array(rows)
        o1 = r[:5, 3] - r[:5, 0]; o2 = r[5:, 7] - r[5:, 4]
        log(f'supply check: drain Agilent - setpoint {o1.mean()*1e3:+.1f} +- {o1.std()*1e3:.1f} mV, Rigol CH1 readback - '
            f'setpoint {(r[:5, 1] - r[:5, 0]).mean()*1e3:+.1f} mV; VDD09 2701 - setpoint {o2.mean()*1e3:+.1f} +- '
            f'{o2.std()*1e3:.1f} mV, Rigol CH2 readback - setpoint {(r[5:, 5] - r[5:, 4]).mean()*1e3:+.1f} mV')
        log('supply check: ' + ('OK - each meter follows its own supply, no cross-talk, no current with the pMOS off'
                                if not bad else 'PROBLEMS: ' + '; '.join(bad)))
        return r, bad

    def set_drain(self, vsd):
        if POL == 'nmos':
            return self.set_drain_nmos(vsd)
        return self.set_drain_pmos(vsd)

    def set_drain_nmos(self, vds):
        """servo on the Agilent: V_d - |I|(R_d+R_s) = V_DS; setpoint up to VSET_MAX_N for the IR drop"""
        R = self.rs + self.rd
        v = self.d_set(vds + max(self.drop, 0.0))
        d = self.settle(self.vd); i = self.i(); self.last_i = abs(i)
        n = 0
        for n in range(1, MAX_ITER + 1):
            tgt = vds + abs(i) * R
            err = tgt - d
            if abs(err) <= VDS_TOL:
                break
            new = round(min(max(v + err, 0.0), VSET_MAX_N), 3)
            if abs(new - v) < 0.0005:
                break
            v = self.d_set(new); d = self.settle(self.vd); i = self.i(); self.last_i = abs(i)
        lim = d < vds + abs(i) * R - VDS_LIM_TOL                 # setpoint cap reached
        self.drop = v - d
        self.guard(f'V_DS {vds}')
        return d, i, v, n, lim

    def set_drain_pmos(self, vsd):
        """servo on the Agilent: V_S0 - |I|(R_s+R_d) - V_d = V_SD. Returns vd, i, setpoint, n, floor_limited"""
        R = self.rs + self.rd
        tgt = max(self.vs0 + self.comp - vsd, 0.0)
        v = self.d_set(tgt + self.drop)
        d = self.settle(self.vd); i = self.i()
        n = 0
        for n in range(1, MAX_ITER + 1):
            if self.comp_update(i):
                d = self.settle(self.vd); i = self.i()
            tgt = max(self.vs_chip(i) - abs(i) * self.rd - vsd, 0.0)
            err = tgt - d
            if abs(err) <= VDS_TOL:
                break
            new = round(min(max(v + err, 0.0), self.vs0), 3)
            if abs(new - v) < 0.0005 and abs(err) > 0.0006:   # sub-mV error: one Rigol LSB toward the target
                new = round(min(max(v + np.sign(err) * 0.001, 0.0), self.vs0), 3)
            if abs(new - v) < 0.0005:
                break
            v = self.d_set(new); d = self.settle(self.vd); i = self.i()
        floor = d > tgt + VDS_LIM_TOL       # drain above target: Rigol at its 0 V floor (IR drop) or not sinking
        if floor and v > 0.0005:
            log(f'  WARNING V_SD {vsd}: drain {d:.3f} V above target {tgt:.3f} V with Rigol at {v:.3f} V, '
                f'|I| {abs(i)*1e3:.2f} mA - Rigol not holding the drain (sink limit?)')
        self.drop = v - d
        self.guard(f'V_SD {vsd}')
        return d, i, v, n, floor


def main():
    global WIRING, VDD18_SET, VDS_TOL, I_ABORT, VDD09_CC, DRAIN_CC, DRAIN_OCP, DRAIN_OVP, POL, VSET_MAX_N, METERS_SWAPPED, QUIET, VDD09_MAX, VDD09_COMP, COMP
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', default='quick', choices=list(PRESETS))
    ap.add_argument('--device', default='M7'); ap.add_argument('--W', default='8u'); ap.add_argument('--L', default='30n')
    ap.add_argument('--flavor', default='ulvt'); ap.add_argument('--navg', type=int, default=10)
    ap.add_argument('--delay', type=float, default=0.9)
    ap.add_argument('--rd', type=float, default=0.0); ap.add_argument('--rs', type=float, default=0.0)
    ap.add_argument('--iabort', type=float, default=I_ABORT, help='|I_D| abort (A), <= 0.045')
    ap.add_argument('--polarity', default='pmos', choices=['pmos', 'nmos'])
    ap.add_argument('--vgs-min', type=float, default=None, help='only |V_GS| >= this (e.g. to finish an aborted run)')
    ap.add_argument('--vset-max', type=float, default=1.0, help='nMOS drain setpoint cap (V), <= 1.5')
    ap.add_argument('--out', default='/home/electron/data/xtor_IV_RT_11052026')
    ap.add_argument('--swap-meters', action='store_true',
                    help='Keithley 2701 measures the drain and the Agilent the gate (default: Agilent drain, 2701 gate)')
    ap.add_argument('--vds', type=float, nargs='+', default=None, help='|V_DS| list overriding the preset (V)')
    ap.add_argument('--vsg', type=float, nargs=3, default=None, metavar=('START', 'STOP', 'STEP'),
                    help='|V_GS| grid overriding the preset: START..STOP (inclusive) in STEP (V), within [0, 0.9]')
    ap.add_argument('--tag', default=None, help='replaces the preset name in the file name')
    ap.add_argument('--check-vg', type=float, nargs='+', default=None,
                    help='--check gate voltages (V); default pMOS 0.91 0.7 0.5 0.3 0, nMOS 0.3 0.5 0.7 0.9 (after V_G 0)')
    ap.add_argument('--icap', type=float, default=None,
                    help='soft |I_D| cap (A): after a V_GS row whose max |I_D| exceeds it, the sweep ends normally '
                         '(higher V_GS skipped). Must be below --iabort')
    ap.add_argument('--quiet', action='store_true', help='no spoken announcement on success')
    ap.add_argument('--vdd09-comp', type=float, default=None, metavar='VMAX',
                    help='pMOS: raise the VDD09 setpoint by |I| R_s (needs --rs) up to VMAX (<= 1.15 V) so the chip source stays ~V_S0')
    ap.add_argument('--cond', default='RT', help='condition prefix of the file name, e.g. RT or 4K')
    ap.add_argument('--vdd18', type=float, default=VDD18_SET, help='VDD18 (Rigol CH2) setpoint, <= 1.80 V; 0.553 = old value')
    ap.add_argument('--vds-tol', type=float, default=VDS_TOL, help='drain servo tolerance (V), >= 0.001 (Rigol 1 mV steps)')
    ap.add_argument('--check', action='store_true', help='alive check only (power-up, off/turn-on, V_S0), no sweep')
    ap.add_argument('--supply-check', action='store_true',
                    help='pMOS rigol: power up with the pMOS off, step the drain and VDD09 setpoints, check each meter '
                         'follows its own supply (Agilent drain, 2701 VDD09) with no cross-talk; no sweep')
    cg = ap.add_mutually_exclusive_group()
    cg.add_argument('--comp', dest='comp', action='store_true', default=None,
                    help='WITH compensation (default for --preset fine): servo VDD09 and the drain each point so the '
                         'measured V_S = 0.9 V and V_S - V_D = V_SD (pMOS, --wiring rigol)')
    cg.add_argument('--no-comp', dest='comp', action='store_false',
                    help='WITHOUT compensation (default for --preset quick): apply the set values, record measured V')
    ap.add_argument('--wiring', default=WIRING, choices=['rigol', 'siglent'],
                    help='rigol (12/01/2026): Rigol CH1 drain, CH2 VDD09 (2701 DCV), 2100 = I_D, Siglent CH2 gate; '
                         'siglent (11/05/2026): Siglent CH1 VDD09, Rigol CH2 VDD18, 2100 = I_D, 2701 = V_G')
    args = ap.parse_args()
    WIRING = args.wiring
    POL = args.polarity
    if not 0.3 <= args.vdd18 <= 1.80:
        sys.exit('--vdd18 must be in [0.3, 1.80] V')
    if not 0.001 <= args.vds_tol <= 0.02:
        sys.exit('--vds-tol must be in [0.001, 0.02] V')
    VDD18_SET, VDS_TOL = round(args.vdd18, 3), args.vds_tol
    METERS_SWAPPED = args.swap_meters
    QUIET = args.quiet
    if args.icap is not None and not 0 < args.icap < args.iabort:
        sys.exit('--icap must be in (0, --iabort)')
    if not V_MAX <= args.vset_max <= 1.5:
        sys.exit('--vset-max must be in [0.9, 1.5] V')
    VSET_MAX_N = round(args.vset_max, 2)
    if args.vdd09_comp is not None:
        if POL != 'pmos' or args.rs <= 0 or not V_MAX <= args.vdd09_comp <= 1.15:
            sys.exit('--vdd09-comp: pMOS only, needs --rs > 0, VMAX in [0.9, 1.15] V')
        VDD09_COMP, VDD09_MAX = True, round(args.vdd09_comp, 3 if WIRING == 'rigol' else 2)
    if POL == 'nmos':
        DRAIN_OVP = round(VSET_MAX_N + 0.1, 2)
    if not 0 < args.iabort <= 0.045:
        sys.exit('--iabort must be in (0, 0.045] A')
    I_ABORT = args.iabort
    VDD09_CC = round(np.ceil(I_ABORT / 0.01 - 1e-9) * 0.01 + 0.01, 2)      # Siglent: 10 mA resolution
    if WIRING == 'rigol':
        VDD09_CC = round(I_ABORT + 0.005, 3)
    DRAIN_CC, DRAIN_OCP = round(I_ABORT + 0.005, 3), round(I_ABORT + 0.010, 3)
    NEW = POL == 'pmos' and WIRING == 'rigol'          # --comp / --no-comp sweep (user 12/03/2026)
    COMP = (PRESET_COMP[args.preset] if args.comp is None else args.comp) and NEW
    if args.comp is not None and not NEW:
        sys.exit('--comp / --no-comp: pMOS with --wiring rigol only')
    if NEW and args.vdd09_comp is not None:
        sys.exit('--vdd09-comp is the old R_s-based compensation; use --comp / --no-comp with --wiring rigol')
    if args.supply_check and not NEW:
        sys.exit('--supply-check: pMOS with --wiring rigol only')
    os.makedirs(args.out, exist_ok=True)
    p = PRESETS[args.preset]
    VSD = np.round(p['VDS'], 4); VSG = np.round(p['VGS'], 4)
    if args.vds is not None:
        VSD = np.round(np.array(sorted(args.vds)), 4)
        if VSD.min() < 0 or VSD.max() > V_MAX + 1e-9:
            sys.exit('--vds values must be in [0, 0.9] V')
    if args.vsg is not None:
        a0, a1, st = args.vsg
        if not (0 <= a0 < a1 <= V_MAX + 1e-9 and 0.005 <= st <= 0.2):
            sys.exit('--vsg: need 0 <= START < STOP <= 0.9, STEP in [0.005, 0.2] V')
        VSG = np.round(np.arange(a0, a1 + st / 2, st), 4)
    if args.vgs_min is not None:
        VSG = VSG[VSG >= args.vgs_min - 1e-9]
    name = f'{args.cond}_{args.device}_{args.W}_{args.L}_{POL}_{args.flavor}_{"check" if args.check else "supplycheck" if args.supply_check else (args.tag or args.preset) + ("_comp" if COMP else "_nocomp" if NEW else "")}_{datetime.now():%m%d_%H%M%S}'
    fn = f'{args.out}/{name}.npz'
    b = Bench(args.delay, args.rd, args.rs)
    nG, nD = len(VSG), len(VSD)
    I = np.full((nG, nD, args.navg), np.nan); Vd = np.full((nG, nD), np.nan); Vg = np.full((nG, nD), np.nan)
    Vset = np.full((nG, nD), np.nan); niter = np.zeros((nG, nD), int); floor = np.zeros((nG, nD), bool)
    rails = np.full((nG, 2), np.nan)
    vdd09 = np.full((nG, nD), np.nan); glim = np.zeros((nG, nD), bool)
    Vs = np.full((nG, nD), np.nan)                     # measured VDD09 = source (2701), rigol wiring

    def save():
        np.savez(fn, VGS=VSG, VDS=VSD, I=I, Vd_meas=Vd, Vg_meas=Vg, Vd_set=Vset, n_iter=niter, rails=rails,
                 Rd=b.rd, Rs=b.rs, delay=b.delay, n_avg=args.navg, isign=b.isign, VS0=b.vs0,
                 sink_limited=floor, gate_limited=glim, vdd09_set=vdd09, Vs_meas=Vs, comp=COMP,
                 meta=json.dumps(vars(args)))
    try:
        b.meters()
        if WIRING == 'rigol':
            log('wiring rigol: drain = Rigol CH1 (Agilent), VDD09 = Rigol CH2 (Keithley 2701 DCV), gate = Siglent CH2 '
                '(readback), current = Keithley 2100; VDD18 unused, Siglent CH1 untouched')
        else:
            log('meters: drain = ' + ('Keithley 2701, gate = Agilent 34461A' if METERS_SWAPPED else
                'Agilent 34461A, gate = Keithley 2701') + ', current = Keithley 2100')
        log(f'limits: |I_D| abort {I_ABORT*1e3:.0f} mA, VDD09 ({"Rigol CH2" if WIRING == "rigol" else "Siglent CH1"}) CC {VDD09_CC*1e3:.0f} mA, drain (Rigol CH1) '
            f'CC {DRAIN_CC*1e3:.0f} / OCP {DRAIN_OCP*1e3:.0f} / OVP {DRAIN_OVP:.2f}, ' +
            (f'drain <= VDD09' if POL == 'pmos' else f'drain setpoint <= {VSET_MAX_N} V, measured drain <= 0.92 V'))
        log(f'baseline: drain {b.vd()*1e3:.1f} mV, gate {b.vg()*1e3:.1f} mV, I {b.iraw()*1e6:.2f} uA' +
            (f', VDD09 {b.vdd_meas()*1e3:.1f} mV' if WIRING == 'rigol' else ''))
        b.power_up()
        if args.supply_check:
            r, bad = b.supply_check()
            np.savez(fn, rows=r, cols=np.array(['drain_set', 'drain_rb', 'drain_rb_I', 'agilent', 'vdd09_set',
                     'vdd09_rb', 'vdd09_rb_I', 'k2701', 'gate_rb', 'I_D']), problems=np.array(bad, dtype=object))
            b.shutdown()
            announce(f'{args.device} supply check ' + ('completed' if not bad else 'found problems'), fail=bool(bad))
            return
        if args.check:
            if POL == 'pmos':
                b.check_pmos(args.check_vg or (0.91, 0.7, 0.5, 0.3, 0.0)); b.measure_vs0()
            else:
                b.check_nmos(args.check_vg or (0.3, 0.5, 0.7, 0.9))
            b.shutdown()
            announce(f'{args.device} {POL} check succeeded')
            return
        if POL == 'pmos':
            b.measure_vs0()
            # back to V_SD = 0 and off before the sweep
            b.d_set(b.vs0); b.settle(b.vd, 0.6)
            b.s_set(GATE_CH, min(VDD09_SET + 0.01, 0.92)); b.settle(b.vg, 0.6)
        else:
            b.check_nmos()
        if NEW:
            log(f'compensation {"ON: VDD09 servoed to the 2701 = " + str(VDD09_SET) + " V, drain to V_S(meas) - V_SD, gate to V_S(meas) - V_SG" if COMP else "OFF: set values applied (VDD09 Rigol CH2 " + f"{b.vdd_sp0:.3f}" + " = zero-current trim, drain " + str(VDD09_SET) + " - V_SD, gate " + str(VDD09_SET) + " - V_SG); measured V_D, V_S, V_G recorded"}')
        log(f'sweep {name}: {nG} V_SG x {nD} V_SD, N_avg {args.navg}, delay {b.delay*1e3:.0f} ms, '
            f'Rd {b.rd} ohm, Rs {b.rs} ohm, VDD18 set {VDD18_SET} V, drain servo tol {VDS_TOL*1e3:.1f} mV')
        bar = tqdm(total=nG * nD, desc=f'{args.device} {POL} IV', unit='pt', dynamic_ncols=True, file=sys.stdout)
        t0 = time.time()
        for a, vsg in enumerate(VSG):
            b.drop = 0.0
            if NEW:
                b.vdd_back_to_zero_current()                          # before the current drops (no overshoot)
                b.d_set(min(b.vs0, VDD09_SET)); b.settle(b.vd, 0.5)   # V_SD = 0 before the gate moves
                if COMP:
                    b.vdd_set(VDD09_SET)
                g_tgt = (b.vs_last if COMP else VDD09_SET) - vsg
                b.gate_to(g_tgt, servo=COMP)
                for c, vsd in enumerate(VSD):
                    if COMP:
                        d, i0, vs, n, fl = b.point_comp(vsd)
                    else:
                        vs = b.d_set(VDD09_SET - vsd); d = b.settle(b.vd); n, fl = 0, False
                    I[a, c] = b.i(args.navg)
                    Vd[a, c], Vg[a, c] = b.guard(f'V_SG {vsg} V_SD {vsd}')
                    Vs[a, c] = b.vs_mean(2)
                    Vset[a, c], niter[a, c], floor[a, c] = vs, n, fl
                    vdd09[a, c], glim[a, c] = float(b.rig.query(f':SOUR{VDD09_RCH}:VOLT?')), b.gate_lim
                    bar.set_postfix_str(f'V_SG {vsg:.2f} V_SD {vsd:.2f} I {np.mean(I[a, c])*1e3:.3f} mA')
                    bar.update(1)
                rails[a] = [b.vdd_meas(), b.r_meas(VDD09_RCH)[0]]
                b.vdd_back_to_zero_current()
                b.d_set(min(b.vs0, VDD09_SET))
                Im = I[a].mean(-1)
                log(f'V_SG {vsg:.3f} (gate {np.nanmean(Vg[a]):.3f} V, V_S {np.nanmean(Vs[a]):.4f} V, meas V_SG '
                    f'{np.nanmean(Vs[a] - Vg[a]):.3f}): |I_D| [mA] ' + ' '.join(f'{x*1e3:.4f}' for x in Im)
                    + ((' | target not reached at V_SD ' + str(VSD[floor[a]].tolist())) if floor[a].any() else ''))
                save()
                if args.icap is not None and np.nanmax(np.abs(Im)) > args.icap:
                    log(f'soft cap: max |I_D| {np.nanmax(np.abs(Im))*1e3:.2f} mA > {args.icap*1e3:.1f} mA - higher V_SG skipped')
                    bar.update((nG - a - 1) * nD)
                    break
                continue
            if POL == 'pmos':
                b.comp_reset()                                        # VDD09 back to 0.9 V first
                b.d_set(b.vs0); b.settle(b.vd, 0.5)                   # V_SD = 0 before the gate moves
            else:
                b.d_set(0.0); b.wait_for(b.vd, 0.0, 0.01, 10)         # V_DS = 0 before the gate moves
            b.set_gate(vsg)
            for c, vsd in enumerate(VSD):
                d, i0, vs, n, fl = b.set_drain(vsd)
                if b.rs:
                    b.set_gate(vsg, i0)
                    if b.comp_update(b.i()):                    # source moved with the new current: redo the gate
                        b.set_gate(vsg, b.i())
                I[a, c] = b.i(args.navg)
                Vd[a, c], Vg[a, c] = b.guard(f'V_SG {vsg} V_SD {vsd}')
                Vset[a, c], niter[a, c], floor[a, c] = vs, n, fl
                vdd09[a, c], glim[a, c] = VDD09_SET + b.comp, b.gate_lim
                bar.set_postfix_str(f'V_SG {vsg:.2f} V_SD {vsd:.2f} I {np.mean(I[a, c])*1e3:.3f} mA')
                bar.update(1)
            rails[a] = ([b.vdd_meas(), b.r_meas(VDD09_RCH)[0]] if WIRING == 'rigol' else
                        [float(b.sig.query(f'MEAS:VOLT? CH{VDD09_CH}')), b.r_meas(VDD18_CH)[0]])
            if POL == 'pmos':
                b.comp_reset()
            b.d_set(b.vs0 if POL == 'pmos' else 0.0)
            Im = I[a].mean(-1)
            log(f'V_SG {vsg:.3f} (gate {np.nanmean(Vg[a]):.3f} V): |I_D| [mA] ' + ' '.join(f'{x*1e3:.4f}' for x in Im)
                + ((' | drain target not reached (floor/cap) at ' + str(VSD[floor[a]].tolist())) if floor[a].any() else ''))
            save()
            if args.icap is not None and np.nanmax(np.abs(Im)) > args.icap:
                log(f'soft cap: max |I_D| {np.nanmax(np.abs(Im))*1e3:.2f} mA > {args.icap*1e3:.1f} mA at V_SG {vsg:.3f} '
                    f'- higher V_SG skipped')
                bar.update((nG - a - 1) * nD)
                break
        bar.close()
        log(f'sweep done in {time.time()-t0:.0f} s'); save(); log(f'saved {fn}')
    except (Abort, Exception, KeyboardInterrupt) as e:
        log(f'ABORT: {type(e).__name__}: {e}')
        save()
        b.shutdown()
        announce(f'{args.device} {POL} IV aborted, ' + ('interrupted' if isinstance(e, KeyboardInterrupt) else str(e)[:60]),
                 fail=True)
        raise
    finally:
        with open(f'{args.out}/log_{name}.txt', 'w') as f:
            f.write('\n'.join(LOG) + '\n')
    b.shutdown()
    with open(f'{args.out}/log_{name}.txt', 'w') as f:
        f.write('\n'.join(LOG) + '\n')
    announce(f'{args.device} {POL} IV sweep succeeded')


if __name__ == '__main__':
    main()
