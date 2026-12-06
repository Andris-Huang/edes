"""11/07 cryo-DAC at 4 K: ch0 transfer curve + INL/DNL at several VDD18 values, one after the other.
    python inl_vdd_sweep.py [--vdd 0.8 1.0 1.2 1.4 1.6 1.8] [--dmm 2100|2701]

Per VDD18 point the measurement of testing_11052026/ch0_inl_scan.run (flush-then-load, load errors reloaded):
noise at 0x0000/0x8000/0xFFFF, coarse sweep every 1024 codes, 16-code windows at the major carries,
carry DNL for all 16 bits -> <ROOT>/vdd_<v>/{data,figures} + ch0_summary plot; at the end the
transfer curves are compared
(ch0 meter: 1 V range up to VDD18 1.0 V, 10 V range above, NPLC 10, >10 GOhm) (testing_10292026/ch0_vdd_compare.py). ~21 min per point.
VDD18 is stepped up in <= 0.1 V steps between points with the supplies left on (CH1 = VDD09 0.9 V);
starts from the state check_4k.py leaves (both on) or from both off. Everything is powered down at the end
or on any abort (watchdog of cryo_dac.py: CC 10 mA, collapse, CC bit, CH2 without CH1).
"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np
import cryo_dac as d
import ch0_inl_scan as scan

ROOT = '/home/electron/data/DAC_11072026/inl_vdd/'
VMAX = 1.8                      # user, 11/07: VDD18 sweep up to 1.8 V


def steps_to(v_from, v_to):
    n = max(int(np.ceil(round(abs(v_to - v_from) / 0.1, 6))), 1)
    return [round(x, 2) for x in np.linspace(v_from, v_to, n + 1)[1:]]


def dmm_range(v):
    """1 V range (1.2 V overrange) up to VDD18 1.0 V, 10 V range above."""
    return 1 if v <= 1.05 else 10


def set_range(dmm, rng, kind):
    if kind == '2701':
        dmm.configure_V(rng)
        return
    w = dmm.instrument.write
    w(f'CONF:VOLT:DC {rng}'); w('INP:IMP:AUTO ON'); w('VOLT:DC:NPLC 10')
    w('SAMP:COUN 1'); w('TRIG:COUN 1')               # the IV bench leaves it at 10 samples / trigger
    time.sleep(0.5)
    q = dmm.instrument.query
    assert float(q('SAMP:COUN?')) == 1 and q('INP:IMP:AUTO?').strip() == '1' and float(q('VOLT:DC:NPLC?')) == 10
    print('ch0 meter:', q('CONF?').strip())
    dmm.read()


def start(v_first, kind, v_cap):
    """Bring the bench to CH1 0.9 V, CH2 <= v_first (from off, or adopting running supplies);
    returns (fpga, dmm) with the chain in shift mode and a zero word loaded."""
    d.DMM = kind
    d.V_CAP[d.DAC] = v_cap
    os.makedirs(ROOT, exist_ok=True)

    if d.is_on(d.CORE) or d.is_on(d.DAC):        # left on by check_4k.py: adopt, don't reload the FPGA
        assert d.is_on(d.CORE), 'CH2 on without CH1'
        d.setpoint[d.CORE] = float(d.psu.query(f'CH{d.CORE}:VOLT?'))
        d.setpoint[d.DAC] = float(d.psu.query(f'CH{d.DAC}:VOLT?')) if d.is_on(d.DAC) else 0.0
        assert d.setpoint[d.CORE] == d.V_CORE, d.setpoint
        fpga = d.attach(configure_fpga=False)
        if d.setpoint[d.DAC] > v_first + 1e-6:       # step down; the Siglent can't sink, wait for the rail
            d.set_voltage(d.DAC, v_first)
            t0 = time.time()
            while d.measure(d.DAC)[0] > v_first + 0.02:
                if time.time() - t0 > 120:
                    d.abort(f'CH2 did not fall to {v_first} V in 120 s', fpga)
                time.sleep(1)
            print(f'CH2 down to {d.measure(d.DAC)[0]:.3f} V in {time.time()-t0:.0f} s')
        print('adopted running supplies:', d.setpoint)
    else:
        d.configure(d.CORE, 0.2)
        d.configure(d.DAC, 0.0)
        fpga = d.attach(configure_fpga=True)
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
    dmm = d.open_dmm(1)
    set_range(dmm, 1, kind)
    d.check_psu('start', fpga)
    d.start_shifting(fpga)
    fpga.binary[:] = [0] * 128
    fpga.send(flush=True)

    return fpga, dmm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd', type=float, nargs='+', default=[0.8, 1.0, 1.2, 1.4, 1.6, 1.8])
    ap.add_argument('--dmm', choices=('2100', '2701'), default='2100')
    ap.add_argument('--no-announce', action='store_true', help='no spoken announcement at the end (part of a longer job)')
    a = ap.parse_args()
    assert all(0.6 <= v <= VMAX for v in a.vdd) and list(a.vdd) == sorted(a.vdd), a.vdd
    fpga, dmm = start(a.vdd[0], a.dmm, max(a.vdd))

    t_start, done = time.time(), []
    try:
        for v in a.vdd:
            t0 = time.time()
            d.ramp(d.DAC, steps_to(d.setpoint[d.DAC], v) if d.is_on(d.DAC) else steps_to(0.1, v), fpga, dwell=0.6)
            out = ROOT + f'vdd_{v:.2f}'.replace('.', 'p')
            os.makedirs(out + '/data', exist_ok=True)
            os.makedirs(out + '/figures', exist_ok=True)
            set_range(dmm, dmm_range(v), a.dmm)
            print(f'=== VDD18 {v:.2f} V -> {out}  (ch0 meter range {dmm_range(v)} V)')
            retries = scan.run(fpga, dmm, out)
            fpga.binary[:] = [0] * 128
            fpga.send(flush=True)
            d.check_psu(f'after VDD18 {v:.2f}', fpga)
            subprocess.run([sys.executable, os.path.join(HERE, '..', 'testing_10292026', 'ch0_summary_plot.py'), out],
                           cwd=os.path.join(HERE, '..', 'testing_10292026'), env={**os.environ, 'MPLBACKEND': 'Agg'})
            done.append(v)
            print(f'=== VDD18 {v:.2f} V done in {(time.time()-t0)/60:.1f} min, {sum(retries.values())} reloads '
                  f'(total {(time.time()-t_start)/60:.1f} min)')
            subprocess.run([os.path.expanduser('~/.claude/announce.sh')])     # routine point: beep only
    except BaseException as e:
        d.shutdown(fpga)
        d.announce(f'DAC VDD sweep aborted at VDD {d.setpoint[d.DAC]:.1f} volt, {type(e).__name__}', fail=True)
        raise
    # ramp VDD18 down before switching off
    d.ramp(d.DAC, [x for x in (1.4, 1.0, 0.6, 0.3) if x < d.setpoint[d.DAC]], fpga, dwell=0.3)
    d.shutdown(fpga)
    d.check_psu('powered down')
    subprocess.run([sys.executable, os.path.join(HERE, '..', 'testing_10292026', 'ch0_vdd_compare.py'), ROOT],
                   cwd=os.path.join(HERE, '..', 'testing_10292026'), env={**os.environ, 'MPLBACKEND': 'Agg'})
    if not a.no_announce:
        d.announce(f'DAC VDD sweep succeeded, {len(done)} points in {(time.time()-t_start)/3600:.1f} hours')


if __name__ == '__main__':
    main()
