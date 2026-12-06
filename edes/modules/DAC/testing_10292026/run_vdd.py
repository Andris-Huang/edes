"""Characterize DAC ch0 at one or more DAC supply voltages:  python run_vdd.py 1.5 1.2

For each VDD (CH2 terminal target, 1.0..1.8 V): full power cycle (CH1 on, zeros, CH2 ramped
from 1.0 V with OVP = VDD + 0.1 V), sweep + carry DNL into vdd_<x>p<yy>/, then zeros, CH2 off,
CH1 off, and the summary figure. One announcement at the end, or on a failure.
"""
import os, subprocess, sys
import numpy as np
import dac_bringup as d
from ch0_sweep16 import run_sweep
from ch0_carries import run_carries
from edes.experiments.devices.base import Keithley2100


def folder(vdd):
    return d.ROOT + f'vdd_{vdd:.2f}'.replace('.', 'p')


def run_one(vdd):
    out = folder(vdd)
    os.makedirs(f'{out}/data', exist_ok=True)
    os.makedirs(f'{out}/figures', exist_ok=True)
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both supplies off'
    v_dac = d.step_up(vdd)
    fpga = d.attach()
    dmm = Keithley2100('USB0::1510::8448::1243106::0::INSTR')
    dmm.configure_V(10)
    dmm.instrument.write('INP:IMP:AUTO ON')
    dmm.instrument.write('VOLT:DC:NPLC 10')
    dmm.instrument.timeout = 20000
    assert dmm.instrument.query('INP:IMP:AUTO?').strip() == '1'
    d.start_shifting(fpga, 'shift')
    print(f'=== VDD target {vdd:.3f} V, CH2 terminals {v_dac:.4f} V -> {out}/')
    try:
        run_sweep(fpga, dmm, out)
        run_carries(fpga, dmm, out)
    finally:
        try:
            fpga.binary[:] = [0] * 128
            fpga.send()                      # all bits back to 0, latched
        finally:
            d.shutdown(fpga)                 # pins low, CH2 off, CH1 off
            d.check_psu('powered down', fpga)
            print('CH1', d.psu.query(':OUTP? CH1').strip(), '| CH2', d.psu.query(':OUTP? CH2').strip())
    subprocess.run([sys.executable, 'ch0_summary_plot.py', out], check=True, env={**os.environ, 'MPLBACKEND': 'Agg'})


if __name__ == '__main__':
    vdds = [float(v) for v in sys.argv[1:]]
    done = []
    try:
        for vdd in vdds:
            run_one(vdd)
            done.append(vdd)
    except BaseException as e:
        d.shutdown()
        d.announce(f'DAC VDD test stopped at {vdd} volts: {type(e).__name__}. Supplies are off.', fail=True)
        raise
    finally:
        d.configure_dac(1.8)                 # leave CH2 programmed for the nominal 1.8 V, output off
    d.announce(f'DAC VDD tests done at {" and ".join(f"{v} volts" for v in done)}. Supplies are off.')
