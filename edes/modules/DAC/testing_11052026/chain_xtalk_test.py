"""11/06: do scan_in transitions couple onto scan_clk (extra clock edges) in the cryo cable?
    python chain_xtalk_test.py [--trials 3]

Bit-bang (FPGA static mode, ~0.3-1 ms per pin update), CH1 (VDD09) 0.90 V, CH2 off, scan_en high throughout.
Clock edges exactly as the reference scheme A of chain_phase_test.py; the only change is K extra scan_in
toggles (1-b, b) per bit while scan_clk is low, before the read and the rising edge. scan_in still holds
the intended bit at the edge.

  1. random   flush zeros, load random P with K toggles, read it back while loading random Q with K toggles.
  2. boundary flush zeros, load 64 zeros + 64 ones (one 0->1 boundary), read back while shifting in zeros
              (every bit 0, so with K toggles the line pulses 0->1->0 K times between clock edges).
              Without extra clocks the first 1 comes out at read 64. Extra clock edges caused by the
              toggles push the boundary earlier; lost ones show up as a short run.
Saves /home/electron/data/DAC_11062026/data/chain_xtalk_test.npz.
"""
import argparse, os, time
import numpy as np
import cryo_dac as d

KS = (0, 1, 4, 16)


def load(board, bits, k):
    out = []
    for b in bits:
        b = int(b)
        for _ in range(k):
            board.static(1 - b, 0, 1)
            board.static(b, 0, 1)
        board.static(b, 0, 1)
        out.append(board.returned()[0])
        board.static(b, 1, 1)
        board.static(b, 0, 1)
    return np.array(out)


def main(trials):
    out = d.DATA + 'chain_xtalk_test.npz'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)
    board = fpga.board
    rng = np.random.default_rng(5)
    P = rng.integers(0, 2, 128)
    edge = np.r_[np.zeros(64, int), np.ones(64, int)]
    res = {'P': P, 'edge': edge, 'K': np.array(KS)}
    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        board.static(0, 0, 1)
        for k in KS:
            t0 = time.time()
            errs, bks = [], []
            for _ in range(trials):
                load(board, np.zeros(128, int), 0)
                load(board, P, k)
                b = load(board, rng.integers(0, 2, 128), k)
                bks.append(b)
                errs.append(int((b != P).sum()))
            eds = []
            for _ in range(trials):
                load(board, np.zeros(128, int), 0)
                load(board, edge, 0)                      # boundary loaded cleanly (no toggles)
                eds.append(load(board, np.zeros(128, int), k))
            eds = np.array(eds)
            first1 = [int(np.argmax(e)) if e.any() else -1 for e in eds]
            res[f'random_K{k}'], res[f'edge_K{k}'] = np.array(bks), eds
            print(f'K={k:2d}: random errors/128 {errs}  | boundary: first 1 at read {first1} (expect 64), '
                  f'ones read {eds.sum(1).tolist()} (expect 64)   ({time.time()-t0:.0f} s)')
            print('       boundary readback  ' + ''.join(map(str, eds[0])))
            d.check_psu(f'K={k}', fpga)
            np.savez(out, **res)
    except BaseException as e:
        d.shutdown(fpga)
        np.savez(out, **res)
        d.announce(f'DAC crosstalk test aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=3)
    os.makedirs(d.DATA, exist_ok=True)
    main(ap.parse_args().trials)
