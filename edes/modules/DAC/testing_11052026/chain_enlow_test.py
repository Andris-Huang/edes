"""11/06: load the cryo-DAC with scan_en held LOW while shifting, so scan_out (gated by scan_en) never
switches and cannot kick the chain; check ch0 on the Keithley 2701 against the code.
    python chain_enlow_test.py

CH1 (VDD09) 0.90 V, CH2 (VDD18) 1.00 V. For every ch0 code (others channels get fresh random data each load)
two load methods are interleaved:
  fw     firmware shift at 1 kHz, scan_en high during the shift, then FPGA.latch() (the method so far)
  enlow  bit-bang: per bit (in,clk,en) = (b,0,0) -> (b,1,0) -> (b,0,0); then one scan_en pulse (10 ms) to latch
Each (code, method) is loaded REPS times. ch0 is converted to a code with the endpoints of the same method:
code_meas = (V - V(0x0000)) / (V(0xFFFF) - V(0x0000)) * 65535.
Saves /home/electron/data/DAC_11062026/data/chain_enlow_test.npz.
"""
import os, time
import numpy as np
import cryo_dac as d

CODES = [0x0000, 0xFFFF, 0x8000, 0x7FFF, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x3C3C, 0x0F0F, 0x0001, 0xFFFE]
N_RANDOM = 6
REPS = 2
SETTLE, NREAD = 1.5, 3


def bits_for(code, rng):
    b = rng.integers(0, 2, 128)
    b[:16] = [(code >> k) & 1 for k in range(16)]
    return b


def load_fw(fpga, bits):
    fpga.board.static(None)
    fpga.binary[:] = [int(x) for x in bits]
    fpga.send()                                  # shift with scan_en high, then latch(); ends in static(None)


def load_enlow(fpga, bits):
    s = fpga.board.static
    s(0, 0, 0)
    for b in bits:
        b = int(b)
        s(b, 0, 0)
        s(b, 1, 0)
        s(b, 0, 0)
    s(0, 0, 0)
    time.sleep(0.01)
    s(0, 0, 1)                                   # latch on the scan_en rising edge
    time.sleep(0.01)
    s(0, 0, 0)


def main():
    out = d.DATA + 'chain_enlow_test.npz'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)
    dmm = d.open_dmm(1)
    rng = np.random.default_rng(8)
    codes = CODES + [int(c) for c in rng.integers(0, 0x10000, N_RANDOM)]
    methods = {'fw': load_fw, 'enlow': load_enlow}
    V = {m: np.full((len(codes), REPS), np.nan) for m in methods}
    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        fpga.board.set_en_mode('shift')
        print('scan_clk', fpga.board.set_scan_clk(1e3), 'Hz')
        fpga.board.static(0, 0, 0)
        d.ramp(d.DAC, [0.2, 0.4, 0.6, 0.8, 0.9, 1.0], fpga)
        vdd18 = d.measure(d.DAC)[0]
        t0 = time.time()
        for i, c in enumerate(codes):
            for r in range(REPS):
                for m, f in methods.items():
                    f(fpga, bits_for(c, rng))
                    time.sleep(SETTLE)
                    V[m][i, r] = np.mean([dmm.read() for _ in range(NREAD)])
            print(f'  0x{c:04X}: fw {V["fw"][i]*1e3} mV | enlow {V["enlow"][i]*1e3} mV   ({(time.time()-t0)/60:.1f} min)')
            d.check_psu(f'0x{c:04X}', fpga)
            np.savez(out, codes=np.array(codes), vdd18=vdd18, **{f'V_{m}': V[m] for m in V})
        load_fw(fpga, np.zeros(128, int))
    except BaseException as e:
        d.shutdown(fpga)
        np.savez(out, codes=np.array(codes), **{f'V_{m}': V[m] for m in V})
        d.announce(f'DAC scan enable low test aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')

    codes = np.array(codes)
    print(f'\nVDD18 {vdd18:.3f} V.  code_meas from each method\'s own 0x0000 / 0xFFFF readings; '
          f'diff = code_meas - code (LSB), spread = rep-to-rep (LSB)')
    print(f'{"code":>8s} | {"fw code_meas":>22s} {"diff":>8s} {"spread":>7s} | {"enlow code_meas":>22s} {"diff":>8s} {"spread":>7s}')
    summ = {}
    for m in V:
        v0, vf = np.mean(V[m][0]), np.mean(V[m][1])
        cm = (V[m] - v0) / (vf - v0) * 65535
        summ[m] = cm
    for i, c in enumerate(codes):
        row = f'  0x{c:04X} |'
        for m in V:
            cm = summ[m][i]
            row += f' {np.array2string(cm, precision=0, separator=","):>22s} {cm.mean()-c:8.0f} {np.ptp(cm):7.0f} |'
        print(row)
    for m in V:
        dd = np.abs(summ[m].mean(1) - codes)[2:]
        print(f'{m:6s}: median |diff| {np.median(dd):.0f} LSB, max {dd.max():.0f} LSB, '
              f'max rep spread {np.ptp(summ[m], axis=1).max():.0f} LSB')
    np.savez(out, codes=codes, vdd18=vdd18, **{f'V_{m}': V[m] for m in V},
             **{f'code_meas_{m}': summ[m] for m in summ})
    print('saved', out)
    good = np.median(np.abs(summ['enlow'].mean(1) - codes)[2:])
    d.announce(f'DAC scan enable low test finished, median code error {good:.0f} LSB with enable low')


if __name__ == '__main__':
    os.makedirs(d.DATA, exist_ok=True)
    main()
