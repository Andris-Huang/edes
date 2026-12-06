"""11/06: run length vs switching density in the cryo-DAC scan chain.
    python chain_runlength_test.py [--trials 3]

Bit-bang (scheme A of chain_phase_test.py: scan_en high, data set while scan_clk low, read before the
rising edge), CH1 (VDD09) 0.90 V, CH2 off. Every pattern is loaded into a zero-flushed chain and read back
while shifting in zeros, so the only flops that switch on an edge are the pattern's own 0/1 boundaries.

  1. isolated run   one run of w ones (w = 1, 2, 3, 4, 8, 16) starting at bit 40: 2 switching flops/edge
                    for every w. If short runs die here, the problem is run length, not activity.
  2. many runs      n runs of 4 ones separated by 4 zeros (n = 1, 2, 4, 8, 12), starting at bit 8:
                    fixed run length, 2n switching flops/edge. If errors grow with n, it is activity.
Saves /home/electron/data/DAC_11062026/data/chain_runlength_test.npz.
"""
import argparse, os, time
import numpy as np
import cryo_dac as d
from chain_xtalk_test import load

WS = (1, 2, 3, 4, 8, 16)
NS = (1, 2, 4, 8, 12)


def run_pattern(w, start=40):
    p = np.zeros(128, int)
    p[start:start + w] = 1
    return p


def many_runs(n, w=4, start=8):
    p = np.zeros(128, int)
    for i in range(n):
        p[start + 2 * w * i: start + 2 * w * i + w] = 1
    return p


def main(trials):
    out = d.DATA + 'chain_runlength_test.npz'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)
    board = fpga.board
    res = {}
    zeros = np.zeros(128, int)

    def test(name, p, lo, hi):
        backs = []
        for _ in range(trials):
            load(board, zeros, 0)
            load(board, p, 0)
            backs.append(load(board, zeros, 0))
        backs = np.array(backs)
        res[name] = backs
        res[name + '_sent'] = p
        errs = (backs[:, :120] != p[:120]).sum(1).tolist()       # bit 127 (last loaded) excluded: known loss
        print(f'{name:14s} errors {str(errs):14s}  sent {"".join(map(str, p[lo:hi]))}')
        for b in backs:
            print(f'{"":30s}  got  {"".join(map(str, b[lo:hi]))}')
        return errs

    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        board.static(0, 0, 1)
        t0 = time.time()
        print('--- 1. isolated run of w ones at bit 40 (bits 32..72 shown)')
        for w in WS:
            test(f'run_w{w}', run_pattern(w), 32, 72)
        d.check_psu('after part 1', fpga)
        np.savez(out, **res)
        print('--- 2. n runs of 4 ones / 4 zeros from bit 8 (bits 0..112 shown)')
        for n in NS:
            test(f'runs4_n{n}', many_runs(n), 0, 112)
        d.check_psu('after part 2', fpga)
        np.savez(out, **res)
        print(f'({(time.time()-t0)/60:.1f} min)')
    except BaseException as e:
        d.shutdown(fpga)
        np.savez(out, **res)
        d.announce(f'DAC run length test aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=3)
    os.makedirs(d.DATA, exist_ok=True)
    main(ap.parse_args().trials)
