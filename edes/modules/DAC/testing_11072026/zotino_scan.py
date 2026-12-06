"""11/07: ARTIQ Zotino ch0 over its FULL code range, measured exactly like the cryo-DAC ch0 (same code grid,
same file format), so INL / DNL / noise compare in LSB (user: both DACs drive the same trap voltages).
    python zotino_scan.py [--nread 6] [--addr TCPIP::192.168.169.107::1394::SOCKET] [--plot-only]

Zotino = AD5372, 16 bit over +-10 V: V = (code - 0x8000) * 20 V / 2^16, 1 LSB = 305.2 uV (code 0 = -10 V).
Zotino ch0 goes straight to the Keithley 2701 (meter only, no transistor gate, user 11/07); each setpoint is one
artiq_run of one_time_tests/zotino_set_ch0_full.py with the voltage on the exact code grid (~0.55 s).
Measurement set = testing_11052026/ch0_inl_scan.run (no reloads needed, the Zotino has no scan chain):
  noise    20 reads at 0x0000 / 0x8000 / 0xFFFF (8 s settle)
  coarse   every 1024 codes + 0xFFFF, <nread> reads each (2 s settle)
  windows  16 consecutive codes around 0x2000, 0x4000, 0x8000, 0xC000
  carries  all 16 bits: codes n-1, n, n+1, n+2 with n = m 2^(j+1) + 2^j - 1, m mid-range (same n as the cryo DAC)
Meter: 2701 10 V range, NPLC 10, >10 GOhm (overrange reads -> NaN, excluded). ch0 back to 0 V at the end / on error.
Output: /home/electron/data/DAC_11072026/zotino/{data/ch0_sweep16.npz, data/ch0_carries.npz, figures/ch0_summary.png}
(plotted by testing_10292026/ch0_summary_plot.py: 'vdd' = full-scale range 20 V, 'v_offset' = -10 V).
"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np

OUT = '/home/electron/data/DAC_11072026/zotino/'
ARTIQ_DIR = '/home/electron/artiq/experiment/artiq-master'
ARTIQ_RUN = '/home/electron/miniconda3/envs/artiq/bin/artiq_run'
EXP = 'repository/one_time_tests/zotino_set_ch0_full.py'
MID, FSR, V_OFFSET = 0x8000, 20.0, -10.0
LSB = FSR / 2**16
SETTLE, NOISE_SETTLE, NOISE_N = 2.0, 8.0, 20
NOISE_CODES = (0x0000, 0x8000, 0xFFFF)
COARSE_STEP = 1024
WINDOW_CENTERS, WINDOW_HALF = (0x2000, 0x4000, 0x8000, 0xC000), 8


def code_v(c):
    return (int(c) - MID) * LSB


def set_code(c):
    v = code_v(c)
    assert -10.0 <= v <= 10.0 - LSB + 1e-12
    r = subprocess.run([ARTIQ_RUN, '--device-db', 'device_db.py', EXP, 'channel=0', f'voltage={v:.9f}'],
                       cwd=ARTIQ_DIR, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError('artiq_run failed: ' + (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else str(r.returncode)))


class K2701:
    def __init__(self, addr, rng=10):
        import pyvisa
        self.instrument = pyvisa.ResourceManager().open_resource(addr, read_termination='\n', write_termination='\n')
        self.instrument.timeout = 20000
        print('>>> Connected to', self.instrument.query('*IDN?').strip())
        w = self.instrument.write
        w('*CLS'); w(':INIT:CONT OFF'); w(':TRIG:COUN 1'); w(':SAMP:COUN 1')
        w(":SENS:FUNC 'VOLT:DC'"); w(f':SENS:VOLT:DC:RANG {rng}'); w(':SENS:VOLT:DC:NPLC 10')
        w(':SENS:VOLT:DC:IDIV OFF'); w(':FORM:ELEM READ')
        w(':SENS:VOLT:DC:AVER:STAT OFF')   # default filter (moving 10, 0.1 % window) smeared every step < 10 mV (11/08 run 1)
        time.sleep(0.5)
        assert self.instrument.query(':SENS:VOLT:DC:IDIV?').strip() in ('0', 'OFF')
        assert self.instrument.query(':SENS:VOLT:DC:AVER:STAT?').strip() in ('0', 'OFF')

    def read(self):
        x = float(self.instrument.query('READ?').strip().split(',')[0].rstrip('VDC'))
        return np.nan if abs(x) > 1e30 else x


def run(a):
    os.makedirs(OUT + 'data', exist_ok=True)
    os.makedirs(OUT + 'figures', exist_ok=True)
    dmm = K2701(a.addr)
    t0 = time.time()

    def measure(c, settle=SETTLE, n=a.nread):
        set_code(c)
        time.sleep(settle)
        return [dmm.read() for _ in range(n)]

    try:
        noise = {c: np.array(measure(c, NOISE_SETTLE, NOISE_N)) for c in NOISE_CODES}
        for c in NOISE_CODES:
            print(f'  noise 0x{c:04X} ({code_v(c):+8.4f} V): mean {np.nanmean(noise[c])*1e3:11.4f} mV  '
                  f'std {np.nanstd(noise[c])*1e6:6.1f} uV = {np.nanstd(noise[c])/LSB:.3f} LSB')
        codes = np.r_[np.arange(0, 0x10000, COARSE_STEP), 0xFFFF]
        coarse = []
        for i, c in enumerate(codes):
            coarse.append(measure(c))
            if i % 16 == 0:
                print(f'  coarse {i:2d}/{len(codes)} 0x{c:04X}: {np.nanmean(coarse[-1])*1e3:11.4f} mV '
                      f'sigma {np.nanstd(coarse[-1])*1e6:5.1f} uV ({(time.time()-t0)/60:.1f} min)')
        win = {}
        for w in WINDOW_CENTERS:
            wc = np.arange(w - WINDOW_HALF, w + WINDOW_HALF)
            win[w] = (wc, np.array([measure(c) for c in wc]))
            print(f'  window 0x{w:04X}: done ({(time.time()-t0)/60:.1f} min)')
        np.savez(OUT + 'data/ch0_sweep16.npz', vdd=np.array([FSR]), v_offset=V_OFFSET, name='ARTIQ Zotino ch0 (RT)',
                 coarse_codes=codes, coarse=np.array(coarse), noise_codes=np.array(NOISE_CODES),
                 noise=np.array([noise[c] for c in NOISE_CODES]),
                 **{f'win_{w}_codes': win[w][0] for w in win}, **{f'win_{w}_v': win[w][1] for w in win})
        rows = []
        for j in range(16):
            m = (2**16 // 2**(j + 1) - 1) // 2
            n = min(max(m * 2**(j + 1) + 2**j - 1, 1), 0xFFFD)
            r = np.array([measure(c) for c in (n - 1, n, n + 1, n + 2)])
            rows.append((j, n, r))
            st = np.nanmean(r[2]) - np.nanmean(r[1])
            print(f'  j={j:2d} n=0x{n:04X}: step {st*1e6:9.2f} uV = DNL {st/LSB - 1:+.3f} LSB ({(time.time()-t0)/60:.1f} min)')
        np.savez(OUT + 'data/ch0_carries.npz', j=np.array([r[0] for r in rows]), n=np.array([r[1] for r in rows]),
                 reads=np.array([r[2] for r in rows]), vdd=np.array([FSR]), v_offset=V_OFFSET)
    finally:
        try:
            set_code(MID)
            print('Zotino ch0 back to 0 V')
        except Exception as e:
            print('WARNING: could not return Zotino ch0 to 0 V:', e)
    print(f'done in {(time.time()-t0)/60:.1f} min')


def plot():
    subprocess.run([sys.executable, os.path.join(HERE, '..', 'testing_10292026', 'ch0_summary_plot.py'), OUT],
                   check=True, cwd=os.path.join(HERE, '..', 'testing_10292026'), env={**os.environ, 'MPLBACKEND': 'Agg'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nread', type=int, default=6)
    ap.add_argument('--addr', default='TCPIP::192.168.169.107::1394::SOCKET', help='2701 (DHCP: was .104 before 11/07 23:00)')
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    if not a.plot_only:
        run(a)
        subprocess.run([os.path.expanduser('~/.claude/announce.sh')])
    plot()
