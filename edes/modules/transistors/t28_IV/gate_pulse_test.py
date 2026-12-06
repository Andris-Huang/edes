"""nMOS jump trigger test: gate pulses (ARTIQ Zotino ch0) from a base V_GS on the LOW branch of the hysteresis loop.

    python gate_pulse_test.py --device M5 --vds 0.9 --bases 0.320 0.330 0.335 0.340

Drain setpoint fixed (no servo). For each base V_GS and pulse width: approach the base from below in 1 mV steps
(after a reset at --vreset, below the down-edge), then pulses of increasing height (base -> base + dV for `width`,
back to base) until the device switches to the high branch (|I| > --ratio x before and > --ion). After a switch:
reset to --vreset (back to the low branch) and approach again. Each pulse: I before (N readings), I after.
"""
import argparse, json, os, sys, time
from datetime import datetime
import numpy as np
import pmos_iv as P
from zotino_gate import ZotinoGate

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='M5')
ap.add_argument('--vds', type=float, default=0.9)
ap.add_argument('--bases', type=float, nargs='+', default=[0.320, 0.330, 0.335, 0.340])
ap.add_argument('--widths', type=float, nargs='+', default=[1e-5, 1e-3, 0.1])
ap.add_argument('--amps', type=float, nargs='+', default=[0.001, 0.002, 0.005, 0.010, 0.020, 0.040])
ap.add_argument('--vreset', type=float, default=0.290)
ap.add_argument('--navg', type=int, default=5); ap.add_argument('--hold', type=float, default=0.5)
ap.add_argument('--ratio', type=float, default=5.0); ap.add_argument('--ion', type=float, default=0.5e-3)
ap.add_argument('--iabort', type=float, default=0.015)
ap.add_argument('--out', default='/home/electron/data/cooldown_11072026/gate_pulse')
args = ap.parse_args()
if not 0 < args.vds <= 0.9 or any(not 0.2 <= v <= 0.5 for v in args.bases) or max(args.bases) + max(args.amps) > 0.6:
    sys.exit('V_DS in (0, 0.9], bases in [0.2, 0.5] V, base + pulse <= 0.6 V')
P.POL = 'nmos'; P.QUIET = True
P.I_ABORT = args.iabort
P.VDD09_CC = round(np.ceil(P.I_ABORT / 0.01 - 1e-9) * 0.01 + 0.01, 2)
P.DRAIN_CC, P.DRAIN_OCP = round(P.I_ABORT + 0.005, 3), round(P.I_ABORT + 0.010, 3)
os.makedirs(args.out, exist_ok=True)
name = f'pulse_{args.device}_{datetime.now():%m%d_%H%M%S}'
Z = ZotinoGate(); Z.set(0.0)                                   # gate off before power-up
b = P.Bench(delay=args.hold)
rows = []                     # base, width, amp, I_before, I_after, std_before, std_after, Vg_before, Vg_after, Vd_after, switched, t


def save():
    np.savez(f'{args.out}/{name}.npz', rows=np.array(rows, float),
             columns='base width amp I_before I_after std_before std_after Vg_before Vg_after Vd_after switched t'.split(),
             meta=json.dumps(dict(vars(args), zotino_gain=Z.gain, zotino_offset=Z.offset)))


def meas():
    x = np.abs(b.i(args.navg)); vg = b.vg(); vd = b.vd()
    b.guard('pulse test')
    return float(np.mean(x)), float(np.std(x)), vg, vd


def approach(base):
    """reset to the low branch, then step up to base in 1 mV steps"""
    Z.set(args.vreset); time.sleep(1.0)
    for g in np.round(np.arange(args.vreset + 0.001, base + 1e-9, 0.001), 4):
        Z.set(g)
    time.sleep(args.hold)
    i, s, vg, vd = meas()
    P.log(f'  approach {base:.3f}: I {i*1e3:.4f} mA, gate {vg:.4f} V, drain {vd:.4f} V')
    return i


try:
    b.meters(); b.power_up()
    Z.set(0.0); b.wait_for(b.vg, 0.0, 0.01, 30)
    vdset = b.d_set(round(args.vds, 3)); b.settle(b.vd, 0.6)
    P.log(f'V_DS {args.vds}: drain setpoint fixed at {vdset:.3f} V (no servo); pulses from Zotino ch0')
    for base in args.bases:
        for w in args.widths:
            i0 = approach(base)
            if i0 > args.ion:
                P.log(f'  base {base:.3f}: already on the high branch after the approach ({i0*1e3:.3f} mA) - skipped')
                rows.append([base, w, 0.0, i0, i0, 0, 0, np.nan, np.nan, np.nan, 2, time.time()]); save()
                continue
            for a in args.amps:
                ib, sb, vgb, _ = meas()
                Z.pulse(base, base + a, w); time.sleep(args.hold)
                ia, sa, vga, vda = meas()
                sw = ia > args.ratio * ib and ia > args.ion
                rows.append([base, w, a, ib, ia, sb, sa, vgb, vga, vda, float(sw), time.time()]); save()
                P.log(f'  base {base:.3f} width {w:g} s pulse +{a*1e3:.0f} mV (peak {base + a:.3f}): '
                      f'I {ib*1e3:.4f} -> {ia*1e3:.4f} mA' + ('  SWITCHED' if sw else ''))
                if sw:
                    break
    save()
    Z.set(0.0); b.shutdown()
except (P.Abort, Exception, KeyboardInterrupt) as e:
    P.log(f'ABORT: {type(e).__name__}: {e}')
    save()
    try:
        Z.set(0.0)
    except Exception as e2:
        P.log(f'Zotino gate 0 failed: {e2}')
    b.shutdown()
    P.announce(f'{args.device} gate pulse test aborted, {str(e)[:60]}', fail=True)
    raise
finally:
    with open(f'{args.out}/log_{name}.txt', 'w') as f:
        f.write('\n'.join(P.LOG) + '\n')
print('saved', f'{args.out}/{name}.npz')
