"""Quick ch0 scan (~13 min), same file format as testing_10292026 (ch0_sweep16.npz, ch0_carries.npz)
so ch0_summary_plot.py works on it. Fewer points than the full run: coarse sweep every 1024 codes,
dense windows of 16 codes at the major carries, every carry type j at one place (mid-range),
noise at 3 codes. Word = first 16 stream bits, LSB first; every load is latched (FPGA.send).
"""
import time
import numpy as np
import cryo_dac as d

SETTLE, NREAD, APPROACH = 2.0, 6, 6.0
COARSE_STEP = 1024
NOISE_CODES, NOISE_SETTLE, NOISE_N = (0x0000, 0x8000, 0xFFFF), 8.0, 20
WINDOW_CENTERS, WINDOW_HALF = (0x2000, 0x4000, 0x8000, 0xC000), 8


def run_quick(fpga, dmm, out):
    t0 = time.time()
    vdd = []

    def measure(W, settle=SETTLE, n=NREAD):
        fpga.set_code(0, W)
        fpga.send()
        time.sleep(settle)
        return [dmm.read() for _ in range(n)]

    def checkpoint(stage):
        d.check_psu(stage, fpga)
        vdd.append(d.measure(d.DAC)[0])

    fpga.binary[:] = [0] * 128
    noise = {W: np.array(measure(W, NOISE_SETTLE, NOISE_N)) for W in NOISE_CODES}
    for W in NOISE_CODES:
        print(f'  noise 0x{W:04X}: mean {noise[W].mean()*1e3:10.4f} mV  std {noise[W].std()*1e6:6.1f} uV')
    checkpoint('after noise')

    coarse_codes = np.r_[np.arange(0, 0x10000, COARSE_STEP), 0xFFFF]
    coarse = []
    measure(0)
    for i, W in enumerate(coarse_codes):
        coarse.append(measure(int(W)))
        if i % 16 == 0:
            print(f'  coarse {i:2d}/{len(coarse_codes)} 0x{W:04X}: {np.mean(coarse[-1])*1e3:9.3f} mV '
                  f'({(time.time()-t0)/60:.1f} min)')
            checkpoint(f'coarse 0x{W:04X}')

    win = {}
    for c in WINDOW_CENTERS:
        measure(c - 4 * WINDOW_HALF)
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
        measure(n - 1, settle=APPROACH, n=0)
        r = np.array([measure(W) for W in (n - 1, n, n + 1, n + 2)])
        rows.append((j, n, r))
        print(f'  j={j:2d} n=0x{n:04X}: step {(r[2].mean() - r[1].mean())*1e6:10.2f} uV   ({(time.time()-t0)/60:.1f} min)')
        if j % 4 == 3:
            d.check_psu(f'carry j={j}', fpga)
            cvdd.append(d.measure(d.DAC)[0])
    np.savez(f'{out}/data/ch0_carries.npz', j=np.array([r[0] for r in rows]), n=np.array([r[1] for r in rows]),
             reads=np.array([r[2] for r in rows]), vdd=np.array(cvdd))
    print('saved', f'{out}/data/ch0_sweep16.npz', f'{out}/data/ch0_carries.npz')
