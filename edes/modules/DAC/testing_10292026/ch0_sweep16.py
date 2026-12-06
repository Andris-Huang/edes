"""ch0 code-vs-voltage sweep of the 16-bit R-2R DAC (used by run_vdd.py; chip must be powered).

Word = first 16 stream bits, LSB first; every code is loaded once and latched (FPGA.send pulses
scan_en). Keithley 2100: 10 V range, >10 GOhm input, NPLC 10; every raw reading is kept.
"""
import time
import numpy as np
import dac_bringup as d

SETTLE, NREAD = 2.0, 6
NOISE_CODES, NOISE_SETTLE, NOISE_N = (0x0000, 0x4000, 0x8000, 0xC000, 0xFFFF), 8.0, 60
WINDOW_CENTERS = (0x2000, 0x4000, 0x8000, 0xC000)


def run_sweep(fpga, dmm, out):
    """Noise at a few codes, coarse sweep every 256 codes, dense windows at the major carries.
    Saves out/data/ch0_sweep16.npz."""
    t_start = time.time()
    vdd = []

    def measure(W, settle=SETTLE, n=NREAD):
        fpga.set_code(0, W)
        fpga.send()
        time.sleep(settle)
        return [dmm.read() for _ in range(n)]

    fpga.binary[:] = [0] * 128
    noise = {}
    for W in NOISE_CODES:
        noise[W] = np.array(measure(W, NOISE_SETTLE, NOISE_N))
        print(f'  noise 0x{W:04X}: mean {noise[W].mean()*1e3:10.4f} mV  std {noise[W].std()*1e6:6.1f} uV')
    d.check_psu('after noise', fpga)
    vdd.append(d.psu.measure_voltage(d.DAC))

    coarse_codes = np.r_[np.arange(0, 0x10000, 256), 0xFFFF]
    coarse = []
    measure(0)
    for i, W in enumerate(coarse_codes):
        coarse.append(measure(int(W)))
        if i % 32 == 0:
            print(f'  coarse {i:3d}/{len(coarse_codes)} 0x{W:04X}: {np.mean(coarse[-1])*1e3:9.3f} mV '
                  f'({(time.time()-t_start)/60:.1f} min)')
            d.check_psu(f'coarse 0x{W:04X}', fpga)
            vdd.append(d.psu.measure_voltage(d.DAC))

    win = {}
    for c in WINDOW_CENTERS:
        measure(c - 64)
        codes = np.arange(c - 16, c + 16)
        win[c] = (codes, np.array([measure(int(W)) for W in codes]))
        print(f'  window 0x{c:04X}: done ({(time.time()-t_start)/60:.1f} min)')
        d.check_psu(f'window 0x{c:04X}', fpga)
        vdd.append(d.psu.measure_voltage(d.DAC))

    np.savez(f'{out}/data/ch0_sweep16.npz', vdd=np.array(vdd), coarse_codes=coarse_codes, coarse=np.array(coarse),
             noise_codes=np.array(NOISE_CODES), noise=np.array([noise[W] for W in NOISE_CODES]),
             **{f'win_{c}_codes': win[c][0] for c in win}, **{f'win_{c}_v': win[c][1] for c in win})
    print('saved', f'{out}/data/ch0_sweep16.npz')
