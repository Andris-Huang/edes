"""11/06: does moving scan_en relative to scan_clk stop the data race in the scan chain?
    python chain_phase_test.py [--trials 3]

Bit-bang through the FPGA static mode (WireIn 0x05, ~1 ms per pin update), CH1 (VDD09) 0.90 V, CH2 off.
Each scheme is a sequence of pin states (scan_in, scan_clk, scan_en) per bit; 'R' = read scan_out
(scan_out reads 0 whenever scan_en is low, so every R is taken with scan_en high). Per trial:
flush 128 zeros, load random P, load random Q while reading -> compare with P. The read can sit before
or after the edge that shifts, so the comparison takes the best alignment within +-2 bits.
Saves /home/electron/data/DAC_11062026/data/chain_phase_test.npz and prints a table.
"""
import argparse, os, time
import numpy as np
import cryo_dac as d

# b = bit to shift in. Every scheme ends with scan_clk low.
SCHEMES = {
    'A en always high (= firmware)':      lambda b: [(b, 0, 1), 'R', (b, 1, 1), (b, 0, 1)],
    'C en low around the clk pulse':      lambda b: [(b, 0, 1), 'R', (b, 0, 0), (b, 1, 0), (b, 0, 0), (b, 0, 1)],
    'D en rises while clk high':          lambda b: [(b, 0, 1), 'R', (b, 0, 0), (b, 1, 0), (b, 1, 1), (b, 0, 1)],
    'E en pulse inside clk high':         lambda b: [(b, 0, 1), 'R', (b, 0, 0), (b, 1, 0), (b, 1, 1), (b, 1, 0), (b, 0, 0), (b, 0, 1)],
    'F en high at clk rise, low at fall': lambda b: [(b, 0, 1), 'R', (b, 1, 1), (b, 1, 0), (b, 0, 0), (b, 0, 1)],
    'I clk held high, en pulses':         lambda b: [(b, 1, 1), 'R', (b, 1, 0), (b, 1, 1)],
    'J clk held low, en pulses':          lambda b: [(b, 0, 1), 'R', (b, 0, 0), (b, 0, 1)],
}


def load(board, bits, scheme):
    out = []
    for b in bits:
        for s in SCHEMES[scheme](int(b)):
            if s == 'R':
                out.append(board.returned()[0])
            else:
                board.static(*s)
    return np.array(out)


def best_align(back, ref):
    errs = {s: int((np.roll(back, -s)[2:-2] != ref[2:-2]).sum()) for s in range(-2, 3)}
    s = min(errs, key=errs.get)
    return errs[s], s


def main(trials):
    out = d.DATA + 'chain_phase_test.npz'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)
    board = fpga.board
    rng = np.random.default_rng(3)
    P = rng.integers(0, 2, 128)
    res = {'P': P}
    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        board.static(0, 0, 0)
        print(f'{"scheme":36s} errors/124 (best shift) per trial        distinct readbacks')
        for name in SCHEMES:
            t0 = time.time()
            backs, errs = [], []
            for t in range(trials):
                load(board, np.zeros(128, int), name)
                load(board, P, name)
                back = load(board, rng.integers(0, 2, 128), name)
                backs.append(back)
                errs.append(best_align(back, P))
            board.static(0, 0, 0)
            backs = np.array(backs)
            res[name] = backs
            n_uniq = len(np.unique(backs, axis=0))
            print(f'{name:36s} {str(errs):40s} {n_uniq}/{trials}   ones {backs.mean():.2f}  '
                  f'({(time.time()-t0)/trials:.0f} s/trial)')
            d.check_psu(name[:1], fpga)
            np.savez(out, **res)
    except BaseException as e:
        d.shutdown(fpga)
        np.savez(out, **res)
        d.announce(f'DAC phase test aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=3)
    os.makedirs(d.DATA, exist_ok=True)
    main(ap.parse_args().trials)
