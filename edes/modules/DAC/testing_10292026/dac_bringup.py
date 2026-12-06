"""Cryo-DAC first power-up, one step per call:  python dac_bringup.py <step> [args]

  core      CH1 0.9 V on (level shifter + scan chain), CH2 must be off
  chain     shift patterns through the chain and check the previous contents come back
  dac       CH2 1.8 V on (DAC), read ch0 on the Keithley
  ch0       find the bit order: load ch0 with test codes, read the Keithley
  off       pins low, CH2 off, CH1 off

Every step attaches to the already-configured FPGA (no reprogramming) and drives the
pins low first. Chain order (user): scan_in enters at ch7, ch0 is reached last, so the
first 16 bits shifted (fpga.binary[0:16]) end up in ch0.
"""
import os, subprocess, sys, time
sys.path.insert(0, '..')
import numpy as np
from FPGA import FPGA
from edes.experiments.devices.base import RigolDP832A, Keithley2100
from edes.utils.utils import beep_VS, beep_VS_failed

ROOT = '/home/electron/data/DAC_10292026/'          # all data, figures and logs of this bring-up
DATA = ROOT + 'bringup/data/'
CORE, DAC = 1, 2                      # DP822A channels
# CH2 remote sense sees a ~+90 mV ground offset (2026-10-29): the setpoint is lowered by that
# much so the CH2 terminals sit at the target VDD until the grounding is sorted out
SENSE_OFFSET = 0.090
VDD_MAX, VDD_MIN = 1.8, 1.0           # DAC supply targets allowed (min stays above the 0.9 V core)
OVP_MARGIN = 0.10                     # CH2 OVP = target + margin (never above 1.9 V)
DAC_SET = 1.712
LIMITS = {CORE: (0.9, 1.0), DAC: (DAC_SET, 1.9)}   # (setpoint, OVP) in V
I_ABORT = 5e-3                        # software abort, below the 10 mA OCP
I_CC_ABORT = 4.5e-3                   # CH2 at its 5 mA CC limit (reads 1 mA steps; turn-on blips read <= 4 mA)
CORE_MIN = 0.85                       # CH2 only with CH1 at least this high
SCAN_CLK = 1e3

psu = RigolDP832A('USB0::6833::3601::DP8L251900013::0::INSTR')


def announce(text, fail=False):
    """Spoken "Harry" announcement (~/.claude/announce.sh: beep tune, then speech)."""
    print(f'[announce] {text}')
    subprocess.run([os.path.expanduser('~/.claude/announce.sh')] + (['--fail'] if fail else []) + [text])


def configure_dac(vdd):
    """Set the CH2 (DAC) target: setpoint = vdd - SENSE_OFFSET, OVP = vdd + OVP_MARGIN.
    Only with CH2 off."""
    global DAC_SET
    assert VDD_MIN <= vdd <= VDD_MAX, f'VDD {vdd} V outside {VDD_MIN}..{VDD_MAX} V'
    assert not is_on(DAC), 'change the DAC target only with CH2 off'
    DAC_SET = round(vdd - SENSE_OFFSET, 3)
    ovp = round(min(vdd + OVP_MARGIN, 1.9), 3)
    LIMITS[DAC] = (DAC_SET, ovp)
    # constant-current limit below the OCP level, so the turn-on inrush is clamped at 5 mA
    # instead of tripping OCP (CC = OCP = 10 mA tripped twice at turn-on)
    psu.set_current(DAC, 0.005)
    psu.set_voltage(DAC, 1.0)
    psu.set_ovp(DAC, ovp)
    psu.write(f':OUTP:OCP:CLEAR CH{DAC}')
    psu.set_ocp(DAC, 0.010)
    print(f'CH2 target {vdd:.3f} V: setpoint {DAC_SET:.3f} V, OVP {ovp:.3f} V, CC 5 mA, OCP 10 mA')


def configure_core():
    """CH1 (core + level shifter) 0.9 V, CC 5 mA below the 10 mA OCP: CC = OCP = 10 mA tripped
    OCP at turn-on (2026-10-30). Only with CH1 off."""
    assert not is_on(CORE), 'change the core settings only with CH1 off'
    psu.set_voltage(CORE, LIMITS[CORE][0])
    psu.set_current(CORE, 0.005)
    psu.set_ovp(CORE, LIMITS[CORE][1])
    psu.write(f':OUTP:OCP:CLEAR CH{CORE}')
    psu.set_ocp(CORE, 0.010)


def is_on(ch):
    return psu.query(f':OUTP? CH{ch}').strip() == 'ON'


def check_settings(ch):
    v_set = float(psu.query(f':APPL? CH{ch}').split(',')[1])
    prot = psu.protection_status(ch)
    v_nom, ovp = LIMITS[ch]
    assert abs(v_set - v_nom) < 1e-3, f'CH{ch} set to {v_set} V, expected {v_nom} V'
    assert prot['ovp'][0] and prot['ovp'][1] <= ovp and prot['ocp'][0] and prot['ocp'][1] <= 0.010, prot
    assert not (prot['ovp'][2] or prot['ocp'][2]), f'CH{ch} protection tripped: {prot}'


def attach():
    fpga = FPGA(configure=False)
    fpga.board.static(0, 0, 0)
    return fpga


def shutdown(fpga=None):
    if fpga is not None:
        fpga.board.static(0, 0, 0)
    psu.output_off(DAC)
    psu.output_off(CORE)


def check_psu(stage, fpga=None):
    out = {}
    for ch in (CORE, DAC):
        v, i = psu.measure_voltage(ch), psu.measure_current(ch)
        out[ch] = (v, i)
        # CH2 sits in its 5 mA constant-current limit when something draws too much, so the
        # reading never exceeds 5 mA: abort at I_CC_ABORT instead
        if i > I_ABORT or v > LIMITS[ch][1] or (ch == DAC and i >= I_CC_ABORT):
            shutdown(fpga)
            beep_VS_failed()
            raise SystemExit(f'ABORT at {stage}: CH{ch} {v:.3f} V {i*1e3:.2f} mA - pins low, supplies off')
    if out[DAC][0] > 0.3 and out[CORE][0] < CORE_MIN:
        # the 1.8 V rail feeds the unpowered core through the ESD diodes (5 mA at 0.9 V, 2026-10-30)
        shutdown(fpga)
        beep_VS_failed()
        raise SystemExit(f'ABORT at {stage}: CH2 on ({out[DAC][0]:.3f} V) with CH1 at {out[CORE][0]:.3f} V '
                         f'- pins low, supplies off')
    print(f'{stage:>28s}: CH1 {out[CORE][0]:.3f} V {out[CORE][1]*1e3:6.3f} mA | '
          f'CH2 {out[DAC][0]:.3f} V {out[DAC][1]*1e3:6.3f} mA')
    return out


def turn_on(ch, v_ok):
    """Switch a channel on and wait until it reads >= v_ok. The turn-on inrush into the rail
    decoupling sometimes trips the 10 mA OCP before the 5 mA CC regulates (the rail then draws
    ~0 mA): clear and retry, limits unchanged."""
    for attempt in range(3):
        psu.output_on(ch)
        t0 = time.time()
        while psu.measure_voltage(ch) < v_ok and time.time() - t0 < 15:   # DP822A output delay can be long
            time.sleep(0.3)
        if psu.measure_voltage(ch) >= v_ok and not psu.protection_status(ch)['ocp'][2]:
            return
        print(f'CH{ch} turn-on attempt {attempt + 1}: not engaged / OCP tripped, retrying')
        psu.output_off(ch)
        psu.write(f':OUTP:OCP:CLEAR CH{ch}')
        time.sleep(2)
    shutdown()
    raise RuntimeError(f'CH{ch} did not turn on cleanly in 3 attempts - supplies off')


def ramp_on(ch, fpga, seconds=3):
    check_settings(ch)
    turn_on(ch, CORE_MIN if ch == CORE else 0.5 * LIMITS[ch][0])
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(0.3)
        check_psu(f'CH{ch} on, t={time.time()-t0:.1f}s', fpga)


def shift(fpga, bits):
    """Shift 128 bits in, return the 128 bits that came out (the chain's previous contents)."""
    fpga.binary[:] = [int(b) for b in bits]
    fpga.send()
    return np.array([int(c) for c in ''.join(fpga.read())])


def load(fpga, bits):
    """Shift bits in and latch them into the DAC (FPGA.send latches); returns the previous chain contents."""
    return shift(fpga, bits)


def start_shifting(fpga, en_mode):
    fpga.board.set_en_mode(en_mode)
    print('scan_clk', fpga.board.set_scan_clk(SCAN_CLK), 'Hz, scan_en mode', en_mode)
    fpga.board.static(None)


def step_core():
    assert not is_on(DAC), 'CH2 (DAC) is on - core must come up first'
    fpga = attach()
    check_psu('before', fpga)
    ramp_on(CORE, fpga)
    print('returned (scan_out, clk_ret, en_ret):', fpga.board.returned())
    beep_VS()


def step_chain(en_mode='shift'):
    assert is_on(CORE), 'CH1 is off'
    fpga = attach()
    start_shifting(fpga, en_mode)
    rng = np.random.default_rng(7)
    zeros = np.zeros(128, int)
    pats = [rng.integers(0, 2, 128), np.array([1, 1, 0, 0] * 32), zeros]
    first = shift(fpga, zeros)
    print('power-up contents  :', ''.join(map(str, first)))
    prev, ok, log = zeros, True, [first]
    for p in pats:
        back = shift(fpga, p)
        good = (back == prev).all()
        ok &= good
        print(f'sent {"".join(map(str, p[:24]))}..  got previous: {good}  ({int((back != prev).sum())} bit errors)')
        if not good:
            print('  expected', ''.join(map(str, prev)), '\n  got     ', ''.join(map(str, back)))
        log.append(back)
        print('  returned clk edges / en held during shift:', fpga.board.last_shift_returns(),
              '| live (scan_out, clk_ret, en_ret):', fpga.board.returned())
        prev = p
        check_psu('after shift', fpga)
    fpga.board.static(0, 0, 0)
    np.savez(DATA + f'chain_{en_mode}.npz', sent=np.array([zeros] + pats), back=np.array(log), ok=ok)
    print('CHAIN OK' if ok else 'CHAIN FAILED', f'(mode {en_mode}); chain left holding zeros, pins low')
    (beep_VS if ok else beep_VS_failed)()


def step_dac():
    assert is_on(CORE), 'CH1 is off'
    fpga = attach()
    ramp_on(DAC, fpga)
    dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
    dmm.configure_V(10)
    print('ch0 on Keithley:', [round(dmm.read(), 5) for _ in range(3)], 'V')
    beep_VS()


def step_ch0(en_mode='shift'):
    assert is_on(CORE) and is_on(DAC), 'supplies not both on'
    fpga = attach()
    dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
    dmm.configure_V(10)
    start_shifting(fpga, en_mode)
    code = 0x4000                                    # 0.45 V if full scale is 1.8 V
    word = np.array([int(b) for b in f'{code:016b}'])  # MSB first
    rows = []
    for slot in ('first16', 'last16'):
        for order in ('msb_first', 'lsb_first'):
            bits = np.zeros(128, int)
            w = word if order == 'msb_first' else word[::-1]
            if slot == 'first16':
                bits[:16] = w
            else:
                bits[112:] = w
            shift(fpga, bits)
            time.sleep(0.5)
            v = np.mean([dmm.read() for _ in range(3)])
            rows.append((slot, order, v))
            print(f'{slot:>8s} {order:>9s}: ch0 = {v:.5f} V')
            check_psu('after load', fpga)
    shift(fpga, np.zeros(128, int))
    time.sleep(0.5)
    print('back to zeros      : ch0 =', round(dmm.read(), 5), 'V')
    fpga.board.static(0, 0, 0)
    np.save(DATA + f'ch0_bitorder_{en_mode}.npy', np.array(rows, dtype=object), allow_pickle=True)
    beep_VS()


def step_up(vdd=1.8):
    """Full power-up: CH1, zeros into the chain, CH2 ramped from 1.0 V to the target vdd
    (switching on straight at the setpoint tripped the 10 mA OCP), chain loaded with zeros again."""
    vdd = float(vdd)
    configure_dac(vdd)
    fpga = attach()
    if not is_on(CORE):
        configure_core()
        ramp_on(CORE, fpga)
    start_shifting(fpga, 'shift')
    shift(fpga, np.zeros(128, int))
    shift(fpga, np.zeros(128, int))
    v_core = psu.measure_voltage(CORE)
    assert v_core >= CORE_MIN, f'CH1 at {v_core:.3f} V - not turning on CH2'
    psu.set_voltage(DAC, 1.0)
    turn_on(DAC, 0.5)
    check_psu('CH2 on 1.0 V', fpga)
    for v in np.r_[np.arange(1.1, DAC_SET, 0.1), DAC_SET] if DAC_SET > 1.0 else [DAC_SET]:
        psu.set_voltage(DAC, round(v, 3))
        time.sleep(0.5)
        check_psu(f'CH2 ramp {v:.3f} V', fpga)
    check_settings(DAC)
    shift(fpga, np.zeros(128, int))
    shift(fpga, np.zeros(128, int))
    fpga.board.static(0, 0, 0)
    out = check_psu('up', fpga)
    v_dac = out[DAC][0]
    assert abs(v_dac - vdd) < 0.03, f'CH2 terminals {v_dac:.3f} V, target {vdd:.3f} V - check the sense offset'
    beep_VS()
    return v_dac


def step_off():
    fpga = attach()
    shutdown(fpga)
    check_psu('off', fpga)
    beep_VS()


if __name__ == '__main__':
    step, *args = sys.argv[1:]
    {'core': step_core, 'chain': step_chain, 'dac': step_dac, 'ch0': step_ch0, 'up': step_up, 'off': step_off}[step](*args)
