"""Measure the DNL of every carry type of DAC ch0 directly (used by run_vdd.py; chip must be powered).

The step n -> n+1 switches on bit j (j = number of trailing ones of n) and switches off bits
0..j-1, so in a binary-weighted DAC its DNL depends only on j. For each j the codes
n-1, n, n+1, n+2 with n = m*2^(j+1) + 2^j - 1 are read at up to three positions m spread over
the range; only small steps are taken between readings, so the slow settling tail after a
big step does not enter.
"""
import time
import numpy as np
import dac_bringup as d

SETTLE, NREAD, APPROACH = 2.0, 6, 6.0


def positions(j):
    mmax = 2**16 // 2**(j + 1) - 1
    ms = sorted({int(round(r * mmax)) for r in (0.15, 0.5, 0.85)})
    out = [m * 2**(j + 1) + 2**j - 1 for m in ms]
    out = [n for n in out if 1 <= n <= 0xFFFD]
    return out or [0x7FFF]


def run_carries(fpga, dmm, out):
    """Saves out/data/ch0_carries.npz."""
    t0 = time.time()

    def set_code(W):
        fpga.set_code(0, W)
        fpga.send()

    def read():
        time.sleep(SETTLE)
        return np.array([dmm.read() for _ in range(NREAD)])

    rows = []
    fpga.binary[:] = [0] * 128
    vdd = [d.psu.measure_voltage(d.DAC)]
    for j in range(16):
        for n in positions(j):
            set_code(n - 1)
            time.sleep(APPROACH)
            r = []
            for W in (n - 1, n, n + 1, n + 2):
                set_code(W)
                r.append(read())
            rows.append((j, n, np.array(r)))
            print(f'  j={j:2d} n=0x{n:04X}: step {(r[2].mean() - r[1].mean())*1e6:10.2f} uV'
                  f'   ({(time.time()-t0)/60:.1f} min)')
        d.check_psu(f'j={j}', fpga)
        vdd.append(d.psu.measure_voltage(d.DAC))
    np.savez(f'{out}/data/ch0_carries.npz', j=np.array([r[0] for r in rows]), n=np.array([r[1] for r in rows]),
             reads=np.array([r[2] for r in rows]), vdd=np.array(vdd))
    print('saved', f'{out}/data/ch0_carries.npz')
