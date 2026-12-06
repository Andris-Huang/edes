"""Measure the 16 bit weights of DAC ch0, then power down.

For a binary-weighted (R-2R) DAC the output is V(n) = V(0) + sum_k b_k(n) w_k, so the 16
weights give the DNL at every code. Each weight is measured from the bottom,
w_k = V(2^k) - V(0), and from the top, w_k = V(0xFFFF) - V(0xFFFF - 2^k), each against a
reference read just before it to cancel drift. Powers up with dac_bringup.step_up and ends
with zeros latched, pins low, CH2 off, CH1 off.
"""
import time
import numpy as np
import dac_bringup as d
from edes.experiments.devices.base import Keithley2100

SETTLE, NREAD = 4.0, 20


def main():
    d.step_up()
    fpga = d.attach()
    dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
    dmm.configure_V(10)
    k = dmm.instrument
    k.write('INP:IMP:AUTO ON')
    k.write('VOLT:DC:NPLC 10')
    k.timeout = 20000
    d.start_shifting(fpga, 'shift')
    t0 = time.time()

    def measure(W):
        fpga.set_code(0, W)
        fpga.send()
        time.sleep(SETTLE)
        return np.array([dmm.read() for _ in range(NREAD)])

    try:
        fpga.binary[:] = [0] * 128
        vdd = [d.psu.measure_voltage(d.DAC)]
        bottom, top = [], []
        for b in range(16):
            r0, r1 = measure(0), measure(1 << b)
            bottom.append((r0, r1))
            rf, r2 = measure(0xFFFF), measure(0xFFFF ^ (1 << b))
            top.append((rf, r2))
            print(f'bit {b:2d}: bottom {(r1.mean()-r0.mean())*1e6:12.2f} uV   top {(rf.mean()-r2.mean())*1e6:12.2f} uV'
                  f'   ({(time.time()-t0)/60:.1f} min)')
            d.check_psu(f'bit {b}', fpga)
            vdd.append(d.psu.measure_voltage(d.DAC))
        np.savez(d.DATA + 'ch0_bitweights.npz', bottom=np.array(bottom), top=np.array(top), vdd=np.array(vdd))
        print('saved', d.DATA + 'ch0_bitweights.npz')
        d.beep_VS()
    except BaseException:
        d.beep_VS_failed()
        raise
    finally:
        try:
            fpga.binary[:] = [0] * 128
            fpga.send()
        finally:
            d.shutdown(fpga)
            d.check_psu('powered down', fpga)
            print('CH1', d.psu.query(':OUTP? CH1').strip(), '| CH2', d.psu.query(':OUTP? CH2').strip())


if __name__ == '__main__':
    main()
