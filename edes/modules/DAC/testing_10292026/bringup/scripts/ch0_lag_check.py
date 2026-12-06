"""Does ch0 show the code loaded one shift earlier? Load each code twice, read after each.
Powers up (CH1 -> zeros -> CH2) and back down (zeros, pins low, CH2 off, CH1 off)."""
import time
import numpy as np
import dac_bringup as d
from ch0_transfer import word
from edes.experiments.devices.base import Keithley2100


def main():
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC)
    fpga = d.attach()
    dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
    dmm.configure_V(10)
    dmm.instrument.write('INP:IMP:AUTO ON')
    dmm.instrument.write('VOLT:DC:NPLC 10')
    dmm.instrument.timeout = 20000
    rows = []
    try:
        d.ramp_on(d.CORE, fpga)
        d.start_shifting(fpga, 'shift')
        d.shift(fpga, np.zeros(128, int))
        d.shift(fpga, np.zeros(128, int))
        d.ramp_on(d.DAC, fpga)

        def read():
            time.sleep(2.0)
            return np.mean([dmm.read() for _ in range(3)])

        for c in [0, 2048, 4096, 8192, 12288, 16384, 4096, 0, 1 << 14, 1 << 14 | 1]:
            b1 = d.shift(fpga, word(c)); v1 = read()
            b2 = d.shift(fpga, word(c)); v2 = read()
            rows.append((c, v1, v2))
            print(f'code {c:5d}: 1st load {v1*1e3:9.3f} mV   2nd load {v2*1e3:9.3f} mV   '
                  f'ideal {c*1.8041/2**15*1e3:9.3f} | readback ok {(b2 == word(c)).all()}')
        d.check_psu('end of check', fpga)
        np.save(d.DATA + 'ch0_lag_check.npy', np.array(rows))
        d.beep_VS()
    except BaseException:
        d.beep_VS_failed()
        raise
    finally:
        try:
            d.shift(fpga, np.zeros(128, int))
        finally:
            d.shutdown(fpga)
            d.check_psu('powered down', fpga)


if __name__ == '__main__':
    main()
