"""11/08: cryo-DAC ch0 noise + Allan deviation at full scale, 4 K, one VDD18.
    python allan_fs.py --vdd18 1.00 [--duration 300] [--ref 60] [--nplc 1] [--plot-only]

Powers up from both off (CH1 0.9 V, CH2 ramped to VDD18 in <= 0.1 V steps; inl_vdd_sweep.start / cryo_dac
watchdog), loads ch0 = 0xFFFE (full scale, even code: flushed load never toggles scan_out) and checks it against
VDD18, settles 20 s, then reads the Keithley 2100 back-to-back for <duration> s (NPLC <nplc>, fixed range, >10 GOhm,
every read time-stamped); then the same for <ref> s at 0x0000 (meter + output floor). Supply watchdog every 30 s
(the short gaps are kept in the time stamps). Powers down at the end / on any error.
Allan deviation: overlapping, on the voltage samples (dt = median sample interval), tau = m dt, octave-spaced m.
Output: /home/electron/data/DAC_11072026/allan/allan_vdd_<v>.{npz,png,pdf,log}.
"""
import argparse, os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'testing_11052026'))
import numpy as np

OUT = '/home/electron/data/DAC_11072026/allan/'
FS_CODE = 0xFFFE


def oadev(x, dt):
    """overlapping Allan deviation of samples x (same units as x) at tau = m dt, m = 1, 2, 4, ... <= N/4"""
    x = np.asarray(x, float)
    n = len(x)
    c = np.r_[0.0, np.cumsum(x)]
    ms = 2 ** np.arange(int(np.log2(max(n // 4, 1))) + 1)
    taus, ad = [], []
    for m in ms:
        avg = (c[m:] - c[:-m]) / m                     # all overlapping m-sample averages
        dif = avg[m:] - avg[:-m]
        if len(dif) < 2:
            break
        taus.append(m * dt)
        ad.append(np.sqrt(0.5 * np.mean(dif ** 2)))
    return np.array(taus), np.array(ad)


def record(dmm, d, fpga, dur, label):
    t, v = [], []
    t0 = last = time.time()
    while time.time() - t0 < dur:
        v.append(dmm.read()); t.append(time.time() - t0)
        if time.time() - last > 30:
            d.check_psu(f'{label} {time.time()-t0:.0f} s', fpga)
            last = time.time()
    return np.array(t), np.array(v)


def measure(a):
    import inl_vdd_sweep as sw
    d = sw.d
    os.makedirs(OUT, exist_ok=True)
    assert 0.8 <= a.vdd18 <= 1.8
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    fpga, dmm = sw.start(min(a.vdd18, 1.0), '2100', a.vdd18)
    try:
        d.ramp(d.DAC, sw.steps_to(0.1, a.vdd18), fpga, dwell=0.6)
        sw.set_range(dmm, sw.dmm_range(a.vdd18), '2100')
        dmm.instrument.write(f'VOLT:DC:NPLC {a.nplc}')
        assert float(dmm.instrument.query('VOLT:DC:NPLC?')) == a.nplc
        res = {}
        for code, dur, key in ((FS_CODE, a.duration, 'fs'), (0x0000, a.ref, 'zero')):
            for k in range(4):                            # load (+ reload on a chain load error)
                fpga.binary[:] = [0] * 128
                fpga.set_code(0, code)
                fpga.send(flush=True)
                time.sleep(2.0)
                v0 = dmm.read()
                exp = code / 2**16 * d.measure(d.DAC)[0]
                if abs(v0 - exp) < max(0.02 * exp, 2e-3):
                    break
                print(f'  0x{code:04X}: {v0*1e3:.3f} mV vs expected {exp*1e3:.3f} mV -> reload')
            else:
                raise RuntimeError(f'0x{code:04X} did not load')
            print(f'  0x{code:04X} loaded ({v0*1e3:.3f} mV), settling 20 s, then {dur} s of reads')
            time.sleep(20)
            vdd_a = d.check_psu(f'start 0x{code:04X}', fpga)[d.DAC][0]
            t, v = record(dmm, d, fpga, dur, f'0x{code:04X}')
            vdd_b = d.check_psu(f'end 0x{code:04X}', fpga)[d.DAC][0]
            res[key] = (t, v, code, 0.5 * (vdd_a + vdd_b))
            print(f'  0x{code:04X}: {len(v)} reads in {t[-1]:.0f} s ({len(v)/t[-1]:.1f}/s), mean {v.mean()*1e3:.4f} mV, '
                  f'std {v.std()*1e6:.2f} uV')
        fpga.binary[:] = [0] * 128
        fpga.send(flush=True)
    except BaseException as e:
        d.shutdown(fpga)
        d.announce(f'DAC Allan run aborted, {type(e).__name__}', fail=True)
        raise
    d.ramp(d.DAC, [x for x in (1.4, 1.0, 0.6, 0.3) if x < d.setpoint[d.DAC]], fpga, dwell=0.3)
    d.shutdown(fpga)
    d.check_psu('powered down')
    f = OUT + f'allan_vdd_{a.vdd18:.2f}'.replace('.', 'p') + '.npz'
    np.savez(f, vdd18=a.vdd18, nplc=a.nplc, **{f'{k}_t': r[0] for k, r in res.items()},
             **{f'{k}_v': r[1] for k, r in res.items()}, **{f'{k}_code': r[2] for k, r in res.items()},
             **{f'{k}_vdd': r[3] for k, r in res.items()})
    return f


def plot(f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax
    big_plt_font()
    S = np.load(f)
    vdd = float(S['fs_vdd'])
    lsb = float(S['lsb']) if 'lsb' in S.files else vdd / 2**16       # Zotino files carry lsb / name / fixed
    name = str(S['name']) if 'name' in S.files else f'cryo-DAC ch0 at 4 K, VDD18 = {vdd:.2f} V'
    fixed = str(S['fixed']) if 'fixed' in S.files else f'fixed: VDD18 {vdd:.2f} V (Siglent), VDD09 0.9 V, T = 4 K; Keithley 2100'
    fig, ax = plt.subplots(2, 1, figsize=(10, 11))
    out = {}
    for k, c, lab in (('fs', 'C0', f'full scale 0x{int(S["fs_code"]):04X}' if 'lsb' not in S.files else f'code 0x{int(S["fs_code"]):04X}'),
                        ('zero', 'C1', f'code 0x{int(S["zero_code"]):04X} (meter + output floor)')):
        t, v = S[f'{k}_t'], S[f'{k}_v']
        dt = float(np.median(np.diff(t)))
        tau, ad = oadev(v, dt)
        out[k] = (v.mean(), v.std(), dt, tau, ad)
        plot_ax(ax[0], t, (v - v.mean()) * 1e6, '-', color=c, lw=0.6,
                label=f'{lab}: mean {v.mean()*1e3:.4f} mV, $\\sigma$ {v.std()*1e6:.1f} $\\mu$V = {v.std()/lsb:.2f} LSB')
        plot_ax(ax[1], tau, ad * 1e6, 'o-', color=c, lw=1.2, ms=4,
                label=f'{lab}: min {ad.min()*1e6:.2f} $\\mu$V = {ad.min()/lsb:.3f} LSB at $\\tau$ = {tau[np.argmin(ad)]:.1f} s')
    plot_ax(ax[0], [], [], xlabel='time (s)', ylabel='ch0 - mean ($\\mu$V)',
            title=f'{name}: time trace and Allan deviation')
    ax[0].legend(fontsize=9, loc='upper right')
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    plot_ax(ax[1], [], [], xlabel='averaging time $\\tau$ (s)', ylabel='Allan deviation ($\\mu$V)')
    ax[1].legend(fontsize=9, loc='upper right')
    sec = ax[1].secondary_yaxis('right', functions=(lambda y: y / (lsb * 1e6), lambda y: y * lsb * 1e6))
    sec.set_ylabel('Allan deviation (LSB)')
    ax[1].text(0.02, 0.40, f'{fixed} NPLC {float(S["nplc"]):g}, '
               f'>10 G$\\Omega$,\nback-to-back reads, dt = {out["fs"][2]*1e3:.0f} ms; overlapping ADEV, octave $\\tau$; '
               f'1 LSB = {lsb*1e6:.1f} $\\mu$V', transform=ax[1].transAxes, fontsize=9,
               bbox=dict(boxstyle='round', fc='white', ec='0.6', alpha=0.9))
    fig.tight_layout()
    fig.savefig(f.replace('.npz', '.png'), dpi=150); fig.savefig(f.replace('.npz', '.pdf'))
    for k, (m, s, dt, tau, ad) in out.items():
        print(f'{k}: mean {m*1e3:.4f} mV, std {s*1e6:.2f} uV ({s/lsb:.3f} LSB), dt {dt*1e3:.0f} ms, ADEV '
              + ', '.join(f'{x:.2g}s:{y*1e6:.2f}uV' for x, y in zip(tau, ad)))
    print('saved', f.replace('.npz', '.png'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, required=True)
    ap.add_argument('--duration', type=float, default=300)
    ap.add_argument('--ref', type=float, default=60)
    ap.add_argument('--nplc', type=float, default=1)
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    f = OUT + f'allan_vdd_{a.vdd18:.2f}'.replace('.', 'p') + '.npz'
    if not a.plot_only:
        f = measure(a)
    plot(f)
