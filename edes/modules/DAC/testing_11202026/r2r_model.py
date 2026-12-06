"""Voltage-mode R-2R ladder (N bits, 2R legs switched to VREF or GND, 2R termination to GND at the LSB end,
output = MSB node, unloaded). g(code) = I_VREF * R / VREF, from a nodal solve. Unit-cell R then follows from
the supply current: I(code) - I(0) = VREF / R * sum_channels g(code)."""
import numpy as np

N = 16


def node_voltages(code, n=N, vref=1.0):
    """Node k (k = 0 at the LSB) has a 2R leg to bit k's level; nodes k, k+1 joined by R; node 0 has a 2R
    termination to GND; node n-1 is the output (open). Units: R = 1."""
    b = np.array([(code >> k) & 1 for k in range(n)], float) * vref
    G = np.zeros((n, n)); I = np.zeros(n)
    for k in range(n):
        G[k, k] += 0.5; I[k] += 0.5 * b[k]               # 2R leg
        if k == 0:
            G[k, k] += 0.5                                # 2R termination
        if k < n - 1:
            G[k, k] += 1; G[k + 1, k + 1] += 1; G[k, k + 1] -= 1; G[k + 1, k] -= 1
    return np.linalg.solve(G, I), b


def g(code, n=N):
    """Current from VREF in units of VREF/R."""
    v, b = node_voltages(code, n)
    return float(np.sum((b > 0) * (1.0 - v) / 2.0))


if __name__ == '__main__':
    for c in (0x0000, 0x8000, 0x4000, 0xC000, 0xFFFE, 0xFFFF, 0xAAAA, 0x5554, 0x2000, 0x0002):
        v, _ = node_voltages(c)
        print(f'0x{c:04X}  g = {g(c):.5f}   Vout/VREF = {v[-1]:.6f} (ideal {c/2**16:.6f})')
    gs = np.array([g(c) for c in range(0, 1 << N, 2)])
    print('max g over even codes', gs.max(), 'at 0x%04X' % (2 * gs.argmax()))
