"""DAC ch0 transfer curve for DNL/INL, then power down.

ch0 word = first 16 stream bits: p0 = enable (must be 1), p1..p15 = 15-bit code, LSB first.
Measures: bit weights (each bit alone), a coarse sweep every 128 codes, and dense windows
around the major carries. Keithley 2100 on 10 V range, >10 GOhm input, NPLC 10.
Afterwards: all 128 bits shifted to 0, pins low, CH2 off, CH1 off.
"""
import time
import numpy as np
import dac_bringup as d
from edes.experiments.devices.base import Keithley2100

SETTLE, NREAD = 2.0, 4
WINDOWS = [(0x2000 - 16, 0x2000 + 16), (0x4000 - 16, 0x4000 + 16), (0x6000 - 16, 0x6000 + 16)]


def word(code, enable=1):
    bits = np.zeros(128, int)
    bits[0] = enable
    bits[1:16] = [(code >> k) & 1 for k in range(15)]
    return bits


def main():
    assert d.is_on(d.CORE) and d.is_on(d.DAC), 'supplies not both on'
    fpga = d.attach()
    dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
    dmm.configure_V(10)
    k = dmm.instrument
    k.write('INP:IMP:AUTO ON')
    k.write('VOLT:DC:NPLC 10')
    k.timeout = 20000
    assert k.query('INP:IMP:AUTO?').strip() == '1'
    d.start_shifting(fpga, 'shift')
    t_start = time.time()

    def measure(code, enable=1):
        d.shift(fpga, word(code, enable))
        time.sleep(SETTLE)
        r = [dmm.read() for _ in range(NREAD)]
        return np.mean(r), np.std(r)

    try:
        vdd = [d.psu.measure_voltage(d.DAC)]
        print('zero / full scale / bit weights')
        zero = measure(0)
        full = measure(0x7FFF)
        bits = []
        for b in range(15):
            measure(0)                        # approach every bit from zero
            bits.append(measure(1 << b))
            print(f'  bit {b:2d}: {bits[-1][0]*1e3:10.4f} mV')
        disabled = measure(0x7FFF, enable=0)
        print(f'  zero {zero[0]*1e3:.4f} mV, full {full[0]*1e3:.4f} mV, full with p0=0 {disabled[0]*1e3:.4f} mV')
        d.check_psu('after bit weights', fpga)

        coarse_codes = np.r_[np.arange(0, 0x8000, 128), 0x7FFF]
        coarse = []
        measure(0)
        for i, c in enumerate(coarse_codes):
            coarse.append(measure(int(c)))
            if i % 32 == 0:
                print(f'  coarse {i:3d}/{len(coarse_codes)} code {c:5d}: {coarse[-1][0]*1e3:9.3f} mV '
                      f'({(time.time()-t_start)/60:.1f} min)')
                d.check_psu(f'coarse {c}', fpga)
                vdd.append(d.psu.measure_voltage(d.DAC))

        win = {}
        for lo, hi in WINDOWS:
            measure(lo - 64)
            codes = np.arange(lo, hi)
            win[lo] = (codes, np.array([measure(int(c)) for c in codes]))
            print(f'  window {lo}-{hi}: done ({(time.time()-t_start)/60:.1f} min)')
            d.check_psu(f'window {lo}', fpga)
            vdd.append(d.psu.measure_voltage(d.DAC))

        np.savez(d.DATA + 'ch0_transfer.npz', zero=zero, full=full, disabled=disabled, bits=np.array(bits),
                 coarse_codes=coarse_codes, coarse=np.array(coarse), vdd=np.array(vdd),
                 **{f'win_{lo}_codes': win[lo][0] for lo in win}, **{f'win_{lo}_v': win[lo][1] for lo in win})
        print('saved', d.DATA + 'ch0_transfer.npz')
        d.beep_VS()
    except BaseException:
        d.beep_VS_failed()
        raise
    finally:
        try:
            d.shift(fpga, np.zeros(128, int))    # all bits back to 0
        finally:
            d.shutdown(fpga)                     # pins low, CH2 off, CH1 off
            d.check_psu('powered down', fpga)
            print('CH1', d.psu.query(':OUTP? CH1').strip(), '| CH2', d.psu.query(':OUTP? CH2').strip())


if __name__ == '__main__':
    main()
