"""ch0 diagnostics for the 16-bit R-2R DAC (word = first 16 stream bits, LSB first):
noise, one-load lag, role of p0, scan_en mode. Needs the chip powered (dac_bringup.py up);
leaves it powered with the chain at zeros and the pins low."""
import sys, time
import numpy as np
import dac_bringup as d
from edes.experiments.devices.base import Keithley2100

SETTLE, NREAD = 1.5, 5
fpga = d.attach()
dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
dmm.configure_V(10)
dmm.instrument.write('INP:IMP:AUTO ON')
dmm.instrument.write('VOLT:DC:NPLC 10')
dmm.instrument.timeout = 20000
VDD = d.psu.measure_voltage(d.DAC)
log = []


def w16(W):
    bits = np.zeros(128, int)
    bits[:16] = [(W >> p) & 1 for p in range(16)]
    return bits


def ideal(W):
    return W / 2**16 * VDD


def read(n=NREAD):
    time.sleep(SETTLE)
    r = np.array([dmm.read() for _ in range(n)])
    return r.mean(), r.std()


def load(W, tag):
    back = d.shift(fpga, w16(W))
    m, s = read()
    log.append((tag, W, m, s))
    return m


def noise():
    print('--- noise: 30 reads after a double load')
    for W in (0x4000, 0x8000, 0xC000):
        d.shift(fpga, w16(W)); d.shift(fpga, w16(W))
        m, s = read(30)
        log.append(('noise', W, m, s))
        print(f'  0x{W:04X}: mean {m*1e3:10.4f} mV  std {s*1e6:6.2f} uV ({s/(VDD/2**16):.2f} LSB16)  ideal {ideal(W)*1e3:9.3f} mV')


def lag(mode):
    print(f'--- lag test, scan_en mode {mode}: same code loaded 3x in a row')
    d.start_shifting(fpga, mode)
    for W in (0x0000, 0x4000, 0x8000, 0xC000, 0x2000, 0xA000, 0x0000, 0x6000):
        r = [load(W, f'lag_{mode}') for _ in range(3)]
        print(f'  0x{W:04X}: ' + '  '.join(f'{x*1e3:9.3f}' for x in r) + f'  mV   ideal {ideal(W)*1e3:9.3f}')
    d.check_psu(f'after lag {mode}', fpga)


def p0_test():
    print('--- p0: from zeros, double load, p0 = 0 vs 1')
    d.start_shifting(fpga, 'shift')
    for W in (0x1000, 0x1001, 0x4000, 0x4001, 0x8000, 0x8001, 0xFFFE, 0xFFFF):
        load(0, 'p0_pre'); load(0, 'p0_pre')
        r = [load(W, 'p0') for _ in range(2)]
        print(f'  0x{W:04X}: ' + '  '.join(f'{x*1e3:9.3f}' for x in r) + f'  mV   ideal {ideal(W)*1e3:9.3f}')


if __name__ == '__main__':
    assert d.is_on(d.CORE) and d.is_on(d.DAC)
    print(f'VDD = {VDD:.4f} V')
    try:
        d.start_shifting(fpga, 'shift')
        tests = sys.argv[1:] or ['noise', 'lag', 'p0', 'modes']
        if 'noise' in tests: noise()
        if 'lag' in tests: lag('shift')
        if 'p0' in tests: p0_test()
        if 'modes' in tests:
            lag('always'); lag('follow_clk')
        d.beep_VS()
    except BaseException:
        d.beep_VS_failed()
        raise
    finally:
        d.start_shifting(fpga, 'shift')
        d.shift(fpga, np.zeros(128, int))
        fpga.board.static(0, 0, 0)
        np.save(d.DATA + 'ch0_diag.npy', np.array(log, dtype=object), allow_pickle=True)
        d.check_psu('diag end', fpga)
