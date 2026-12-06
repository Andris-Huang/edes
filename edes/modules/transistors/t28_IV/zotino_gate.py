"""Transistor gate driven by ARTIQ Zotino channel 0 (raw DAC output, no experiment calibration / amplifier).

    python zotino_gate.py calibrate [--out DIR]     # step 0..0.9 V, read the gate on the Keithley 2701, fit
    python zotino_gate.py set 0.333                # set the gate to 0.333 V (calibrated)

ZotinoGate().set(v) is used by jump_test.py --zotino. Each set is one artiq_run call (~0.5 s, kernel cached).
Calibration: V_gate = gain * V_dac + offset, stored in zotino_ch0_cal.json next to this file.
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(HERE, 'zotino_ch0_cal.json')
ARTIQ_DIR = '/home/electron/artiq/experiment/artiq-master'
ARTIQ_RUN = '/home/electron/miniconda3/envs/artiq/bin/artiq_run'
EXP = 'repository/one_time_tests/zotino_set_ch0.py'
EXP_PULSE = 'repository/one_time_tests/zotino_pulse_ch0.py'
V_MIN, V_MAX = -0.1, 0.92                     # gate limits (V), also enforced in the ARTIQ experiment


class ZotinoGate:
    def __init__(self, channel=0, cal=True):
        self.channel = channel
        self.gain, self.offset = 1.0, 0.0
        if cal and os.path.exists(CAL_FILE):
            c = json.load(open(CAL_FILE)); self.gain, self.offset = c['gain'], c['offset']
        self.v = None

    def set_raw(self, vdac):
        vdac = round(float(vdac), 6)
        if not V_MIN <= vdac <= V_MAX:
            raise ValueError(f'Zotino setpoint {vdac} V outside [{V_MIN}, {V_MAX}] V')
        r = subprocess.run([ARTIQ_RUN, '--device-db', 'device_db.py', EXP, f'channel={self.channel}', f'voltage={vdac}'],
                           cwd=ARTIQ_DIR, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f'artiq_run failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}')
        self.v = vdac
        return vdac

    def pulse(self, vbase, vpeak, width):
        """one pulse vbase -> vpeak (calibrated V) for width (s), back to vbase, timed by the ARTIQ kernel"""
        b, p = [round((v - self.offset) / self.gain, 6) for v in (vbase, vpeak)]
        for v in (b, p):
            if not V_MIN <= v <= V_MAX:
                raise ValueError(f'Zotino setpoint {v} V outside [{V_MIN}, {V_MAX}] V')
        r = subprocess.run([ARTIQ_RUN, '--device-db', 'device_db.py', EXP_PULSE, f'channel={self.channel}',
                            f'base={b}', f'peak={p}', f'width={width}'], cwd=ARTIQ_DIR, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f'artiq_run (pulse) failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}')
        self.v = b

    def set(self, vgate):
        """set the gate to vgate (V, calibrated); returns the DAC setpoint used"""
        return self.set_raw((vgate - self.offset) / self.gain)


def calibrate(out):
    import pyvisa as visa
    k = visa.ResourceManager('@py').open_resource('TCPIP::192.168.169.107::1394::SOCKET', read_termination='\n',
                                                  write_termination='\n'); k.timeout = 10000
    k.write(':SENS:VOLT:DC:IDIV OFF'); k.write(':SENS:VOLT:DC:AVER:STAT OFF')   # >10 GOhm input (no 10 MOhm divider); default filter (moving 10, 0.1 % window) smears small steps (11/08)
    time.sleep(0.3)
    assert k.query(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF') and k.query(':SENS:VOLT:DC:AVER:STAT?').strip() in ('0', 'OFF'), '2701 not in >10 GOhm / filter-off mode'
    z = ZotinoGate(cal=False)
    vs = np.round(np.r_[np.arange(0.0, 0.9001, 0.05), 0.25, 0.30, 0.33, 0.35, 0.40], 4)
    rows = []
    for v in vs:
        z.set_raw(v); time.sleep(0.5)
        x = [float(k.query('READ?')) for _ in range(5)]
        rows.append((v, np.mean(x), np.std(x)))
        print(f'  set {v:.4f} V -> gate {np.mean(x)*1e3:9.4f} mV (std {np.std(x)*1e6:.1f} uV)')
    z.set_raw(0.0)
    a = np.array(rows); gain, offset = np.polyfit(a[:, 0], a[:, 1], 1)
    res = a[:, 1] - (gain * a[:, 0] + offset)
    print(f'gain {gain:.6f}, offset {offset*1e3:.3f} mV, residual rms {np.std(res)*1e6:.1f} uV, max {np.abs(res).max()*1e6:.1f} uV')
    stamp = datetime.now().strftime('%m%d_%H%M%S')
    json.dump(dict(gain=gain, offset=offset, residual_rms=float(np.std(res)), date=stamp, channel=0,
                   meter='Keithley 2701 on the gate'), open(CAL_FILE, 'w'), indent=1)
    os.makedirs(out, exist_ok=True)
    np.savez(f'{out}/zotino_ch0_cal_{stamp}.npz', v_set=a[:, 0], v_gate=a[:, 1], v_std=a[:, 2], gain=gain, offset=offset)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax
    big_plt_font()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_ax(ax[0], a[:, 0], a[:, 1], '.', c='C0', label='measured', xlabel='Zotino ch0 setpoint (V)', ylabel='gate (V, 2701)')
    plot_ax(ax[0], a[:, 0], gain * a[:, 0] + offset, '-', c='C1', label=f'fit: {gain:.5f} x + {offset*1e3:.2f} mV')
    plot_ax(ax[1], a[:, 0], res * 1e6, '.', c='C0', xlabel='Zotino ch0 setpoint (V)', ylabel='residual (uV)',
            title=f'rms {np.std(res)*1e6:.0f} uV')
    fig.suptitle('Zotino ch0 -> transistor gate calibration: setpoint swept 0-0.9 V, gate read on Keithley 2701 (mean of 5)')
    fig.tight_layout(); fig.savefig(f'{out}/zotino_ch0_cal_{stamp}.png', dpi=150)
    print('saved', CAL_FILE, f'{out}/zotino_ch0_cal_{stamp}.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['calibrate', 'set'])
    ap.add_argument('value', nargs='?', type=float)
    ap.add_argument('--out', default='/home/electron/data/cooldown_11072026/zotino_cal')
    a = ap.parse_args()
    if a.cmd == 'calibrate':
        calibrate(a.out)
    else:
        if a.value is None:
            sys.exit('give the gate voltage')
        print('DAC setpoint', ZotinoGate().set(a.value))
