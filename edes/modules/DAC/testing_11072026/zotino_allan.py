"""11/08: ARTIQ Zotino ch0 noise + Allan deviation at the same output voltage as the cryo-DAC full-scale run.
    python zotino_allan.py [--volt V | --from-cryo] [--duration 300] [--ref 60] [--nplc 1] [--plot-only]

--from-cryo takes the target from the newest allan/allan_vdd_*.npz (mean ch0 voltage at the cryo-DAC full scale)
and the same meter range / NPLC rule as that run (1 V range up to 1.05 V, else 10 V). Zotino ch0 -> Keithley 2701
only (meter, no gate), 2701 filter OFF, >10 GOhm. Sets the nearest Zotino code (LSB 305.2 uV), settles 20 s,
reads back-to-back for <duration> s, then <ref> s at 0 V (code 0x8000) as the floor; ch0 back to 0 V at the end.
Same file layout / plot as allan_fs.py. Output: /home/electron/data/DAC_11072026/allan/zotino_allan_<v>.{npz,png,pdf}.
"""
import argparse, glob, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import zotino_scan as zs
from allan_fs import plot, OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--volt', type=float)
    ap.add_argument('--from-cryo', action='store_true')
    ap.add_argument('--duration', type=float, default=300)
    ap.add_argument('--ref', type=float, default=60)
    ap.add_argument('--nplc', type=float, default=1)
    ap.add_argument('--addr', default='TCPIP::192.168.169.107::1394::SOCKET')
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    if a.from_cryo:
        f = max(glob.glob(OUT + 'allan_vdd_*.npz'), key=os.path.getmtime)
        a.volt = float(np.load(f)['fs_v'].mean())
        print(f'target from {os.path.basename(f)}: {a.volt*1e3:.3f} mV')
    assert a.volt is not None and 0 <= a.volt <= 1.8, 'give --volt (0..1.8 V) or --from-cryo'
    code = zs.MID + int(round(a.volt / zs.LSB))
    out = OUT + f'zotino_allan_{a.volt:.3f}'.replace('.', 'p') + '.npz'
    if a.plot_only:
        return plot(out)
    rng = 1 if a.volt <= 1.05 else 10
    dmm = zs.K2701(a.addr, rng)
    dmm.instrument.write(f':SENS:VOLT:DC:NPLC {a.nplc}')
    assert float(dmm.instrument.query(':SENS:VOLT:DC:NPLC?')) == a.nplc
    res = {}
    try:
        for c, dur, key in ((code, a.duration, 'fs'), (zs.MID, a.ref, 'zero')):
            zs.set_code(c)
            print(f'  Zotino code 0x{c:04X} = {zs.code_v(c)*1e3:.3f} mV set, settling 20 s, then {dur} s of reads')
            time.sleep(20)
            t, v = [], []
            t0 = time.time()
            while time.time() - t0 < dur:
                v.append(dmm.read()); t.append(time.time() - t0)
            t, v = np.array(t), np.array(v)
            res[key] = (t, v, c)
            print(f'  0x{c:04X}: {len(v)} reads in {t[-1]:.0f} s ({len(v)/t[-1]:.1f}/s), mean {np.nanmean(v)*1e3:.4f} mV, '
                  f'std {np.nanstd(v)*1e6:.2f} uV')
    finally:
        try:
            zs.set_code(zs.MID)
            print('Zotino ch0 back to 0 V')
        except Exception as e:
            print('WARNING: could not return Zotino ch0 to 0 V:', e)
    os.makedirs(OUT, exist_ok=True)
    np.savez(out, vdd18=np.nan, nplc=a.nplc, lsb=zs.LSB, name=f'ARTIQ Zotino ch0 (RT), {zs.code_v(code)*1e3:.1f} mV',
             fixed=f'fixed: Zotino code 0x{code:04X} ({zs.code_v(code)*1e3:.3f} mV), RT; Keithley 2701 {rng} V range, filter off,',
             **{f'{k}_t': r[0] for k, r in res.items()}, **{f'{k}_v': r[1] for k, r in res.items()},
             **{f'{k}_code': r[2] for k, r in res.items()}, fs_vdd=20.0, zero_vdd=20.0)
    plot(out)


if __name__ == '__main__':
    main()
