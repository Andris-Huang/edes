"""11/06: flush-then-load. Before each ch0 code, shift 128 zeros through the chain (extra shifts caused by
scan_out switching only pull in more zeros), then load the code on ch0 with every other channel 0.
    python chain_flush_test.py

CH1 (VDD09) 0.90 V, CH2 (VDD18) 1.00 V, firmware shift at 1 kHz (scan_en high during the shift, then
FPGA.latch()), ch0 on the Keithley 2701. Two methods interleaved per code, REPS loads each:
  flush    send(zeros) then send(code)
  noflush  send(code) straight after the previous load (control)
ideal ch0 = code / 2^16 * VDD18 (measured on the Siglent).
Saves /home/electron/data/DAC_11062026/data/chain_flush_test.npz.
"""
import os, time
import numpy as np
import cryo_dac as d

CODES = [0x0000, 0xFFFF, 0x8000, 0x7FFF, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x3C3C, 0x0F0F, 0x0001, 0xFFFE]
N_RANDOM = 6
REPS = 2
SETTLE, NREAD = 1.5, 3


def send(fpga, code=None):
    fpga.binary[:] = [0] * 128
    if code is not None:
        fpga.set_code(0, code)
    fpga.send()


def main():
    out = d.DATA + 'chain_flush_test.npz'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)
    dmm = d.open_dmm(1)
    rng = np.random.default_rng(8)
    codes = CODES + [int(c) for c in rng.integers(0, 0x10000, N_RANDOM)]
    V = {m: np.full((len(codes), REPS), np.nan) for m in ('flush', 'noflush')}
    vdd18 = np.nan

    def save():
        np.savez(out, codes=np.array(codes), vdd18=vdd18, **{f'V_{m}': V[m] for m in V})

    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        d.start_shifting(fpga)
        send(fpga)
        d.ramp(d.DAC, [0.2, 0.4, 0.6, 0.8, 0.9, 1.0], fpga)
        vdd18 = d.measure(d.DAC)[0]
        t0 = time.time()
        for i, c in enumerate(codes):
            for r in range(REPS):
                for m in V:
                    if m == 'flush':
                        send(fpga)
                    send(fpga, c)
                    time.sleep(SETTLE)
                    V[m][i, r] = np.mean([dmm.read() for _ in range(NREAD)])
            ideal = c / 65536 * vdd18
            print(f'  0x{c:04X}: ideal {ideal*1e3:7.2f} mV | flush {np.round(V["flush"][i]*1e3, 2)} mV | '
                  f'noflush {np.round(V["noflush"][i]*1e3, 2)} mV   ({(time.time()-t0)/60:.1f} min)')
            d.check_psu(f'0x{c:04X}', fpga)
            save()
        send(fpga)
    except BaseException as e:
        d.shutdown(fpga)
        save()
        d.announce(f'DAC flush test aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')
    save()

    codes = np.array(codes)
    lsb = vdd18 / 65536
    print(f'\nVDD18 {vdd18:.3f} V, 1 LSB = {lsb*1e6:.1f} uV. error = mean(V) - ideal; spread = load-to-load')
    for m in V:
        err = (V[m].mean(1) - codes * lsb) / lsb
        spread = np.ptp(V[m], axis=1) / lsb
        print(f'{m:8s}: |error| median {np.median(np.abs(err)):8.0f} LSB, max {np.abs(err).max():8.0f} LSB; '
              f'load-to-load spread median {np.median(spread):6.1f} LSB, max {spread.max():8.1f} LSB')
    print('saved', out)
    err = np.abs(V['flush'].mean(1) - codes * lsb) / lsb
    d.announce(f'DAC flush test finished, flush then load median error {np.median(err):.0f} LSB')


if __name__ == '__main__':
    os.makedirs(d.DATA, exist_ok=True)
    main()
