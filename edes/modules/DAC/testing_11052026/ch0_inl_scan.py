"""11/06: ch0 transfer curve, DNL and INL at VDD18 = 1.0 V with flush-then-load.
    python ch0_inl_scan.py [--vdd18 1.0]

Same measurement set and file format as quick_scan.py / testing_10292026 (ch0_sweep16.npz, ch0_carries.npz),
so testing_10292026/ch0_summary_plot.py plots it. Every load is FPGA.send(flush=True) with all other
channels 0. A load whose ch0 is > TOL off the straight line through 0x0000 / 0xFFFE (measured first)
is an extra-shift load error (~x2 or /2), not INL, and is flushed + reloaded (up to MAX_TRY times);
reloads are counted per code and saved. CH1 (VDD09) 0.90 V, Keithley 2701 on ch0.
Output: /home/electron/data/DAC_11062026/quick_vdd_<vdd18>/{data,figures}.
"""
import argparse, os, subprocess, sys, time
import numpy as np
import cryo_dac as d

SETTLE, NREAD, APPROACH = 2.0, 6, 6.0
COARSE_STEP = 1024
NOISE_CODES, NOISE_SETTLE, NOISE_N = (0x0000, 0x8000, 0xFFFF), 8.0, 20
WINDOW_CENTERS, WINDOW_HALF = (0x2000, 0x4000, 0x8000, 0xC000), 8
TOL, MAX_TRY = 1.5e-3, 4
HERE = os.path.dirname(os.path.abspath(__file__))


def run(fpga, dmm, out):
    t0 = time.time()
    vdd, retries = [], {}
    line = {}

    def load(W):
        fpga.binary[:] = [0] * 128
        fpga.set_code(0, int(W))
        fpga.send(flush=True)

    def measure(W, settle=SETTLE, n=NREAD):
        for k in range(MAX_TRY):
            load(W)
            time.sleep(settle)
            r = [dmm.read() for _ in range(max(n, 1))]
            if not line or abs(np.median(r) - (line['v0'] + W * line['g'])) < TOL:
                break
            retries[int(W)] = retries.get(int(W), 0) + 1
            print(f'    0x{W:04X}: {np.median(r)*1e3:.3f} mV, expected {(line["v0"] + W*line["g"])*1e3:.3f} mV '
                  f'-> load error, reload ({k+1})')
        else:
            print(f'    0x{W:04X}: still off after {MAX_TRY} loads, kept')
        return r if n else []

    def checkpoint(stage):
        d.check_psu(stage, fpga)
        vdd.append(d.measure(d.DAC)[0])

    # straight-line reference from two even codes (even + flushed: scan_out never switches)
    v0, vf = np.median(measure(0x0000)), np.median(measure(0xFFFE))
    line.update(v0=v0, g=(vf - v0) / 0xFFFE)
    print(f'  reference: 0x0000 {v0*1e3:.3f} mV, 0xFFFE {vf*1e3:.3f} mV')

    noise = {W: np.array(measure(W, NOISE_SETTLE, NOISE_N)) for W in NOISE_CODES}
    for W in NOISE_CODES:
        print(f'  noise 0x{W:04X}: mean {noise[W].mean()*1e3:10.4f} mV  std {noise[W].std()*1e6:6.1f} uV')
    checkpoint('after noise')

    coarse_codes = np.r_[np.arange(0, 0x10000, COARSE_STEP), 0xFFFF]
    coarse = []
    for i, W in enumerate(coarse_codes):
        coarse.append(measure(int(W)))
        if i % 16 == 0:
            print(f'  coarse {i:2d}/{len(coarse_codes)} 0x{W:04X}: {np.mean(coarse[-1])*1e3:9.3f} mV '
                  f'({(time.time()-t0)/60:.1f} min)')
            checkpoint(f'coarse 0x{W:04X}')

    win = {}
    for c in WINDOW_CENTERS:
        codes = np.arange(c - WINDOW_HALF, c + WINDOW_HALF)
        win[c] = (codes, np.array([measure(int(W)) for W in codes]))
        print(f'  window 0x{c:04X}: done ({(time.time()-t0)/60:.1f} min)')
        checkpoint(f'window 0x{c:04X}')
    np.savez(f'{out}/data/ch0_sweep16.npz', vdd=np.array(vdd), coarse_codes=coarse_codes, coarse=np.array(coarse),
             noise_codes=np.array(NOISE_CODES), noise=np.array([noise[W] for W in NOISE_CODES]),
             **{f'win_{c}_codes': win[c][0] for c in win}, **{f'win_{c}_v': win[c][1] for c in win})

    # carry DNL: step n -> n+1 switches on bit j and off bits 0..j-1, n = m 2^(j+1) + 2^j - 1, m mid-range
    rows, cvdd = [], [d.measure(d.DAC)[0]]
    for j in range(16):
        m = (2**16 // 2**(j + 1) - 1) // 2
        n = min(max(m * 2**(j + 1) + 2**j - 1, 1), 0xFFFD)
        r = np.array([measure(W) for W in (n - 1, n, n + 1, n + 2)])
        rows.append((j, n, r))
        print(f'  j={j:2d} n=0x{n:04X}: step {(r[2].mean() - r[1].mean())*1e6:10.2f} uV   ({(time.time()-t0)/60:.1f} min)')
        if j % 4 == 3:
            d.check_psu(f'carry j={j}', fpga)
            cvdd.append(d.measure(d.DAC)[0])
    np.savez(f'{out}/data/ch0_carries.npz', j=np.array([r[0] for r in rows]), n=np.array([r[1] for r in rows]),
             reads=np.array([r[2] for r in rows]), vdd=np.array(cvdd))
    np.savez(f'{out}/data/reloads.npz', codes=np.array(list(retries), int), reloads=np.array(list(retries.values()), int))
    n_loads = 2 + len(NOISE_CODES) + len(coarse_codes) + len(WINDOW_CENTERS) * 2 * WINDOW_HALF + 16 * 4
    print(f'load errors caught and reloaded: {sum(retries.values())} in ~{n_loads} loads '
          f'({sum(1 for W in retries if W & 1)} odd / {sum(1 for W in retries if not W & 1)} even codes): '
          + ', '.join(f'0x{W:04X} x{k}' for W, k in retries.items()))
    return retries


def main(v18):
    out = d.ROOT + f'quick_vdd_{v18:.2f}'.replace('.', 'p')
    os.makedirs(out + '/data', exist_ok=True)
    os.makedirs(out + '/figures', exist_ok=True)
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    assert v18 <= d.V_CAP[d.DAC]
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)
    dmm = d.open_dmm(1)
    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        d.start_shifting(fpga)
        fpga.binary[:] = [0] * 128
        fpga.send(flush=True)
        d.ramp(d.DAC, [x for x in (0.2, 0.4, 0.6, 0.8, 0.9, 1.0) if x < v18] + [v18], fpga)
        retries = run(fpga, dmm, out)
        fpga.binary[:] = [0] * 128
        fpga.send(flush=True)
    except BaseException as e:
        d.shutdown(fpga)
        d.announce(f'DAC I N L scan aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')
    subprocess.run([sys.executable, os.path.join(HERE, '..', 'testing_10292026', 'ch0_summary_plot.py'), out],
                   check=True, cwd=os.path.join(HERE, '..', 'testing_10292026'), env={**os.environ, 'MPLBACKEND': 'Agg'})
    d.announce(f'DAC I N L scan succeeded, {sum(retries.values())} reloads')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--vdd18', type=float, default=1.0)
    main(ap.parse_args().vdd18)
