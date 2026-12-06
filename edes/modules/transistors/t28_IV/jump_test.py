"""pMOS current-jump diagnostic: slow up/down gate sweep with the drain setpoint FIXED (no servo).
    python jump_test.py --device M8 --vsd 0.60 0.35 --vsg-min 0.34 --vsg-max 0.53 [--out DIR]

Per V_SD: drain set once to V_S0 - V_SD (Rigol CH1, no IR compensation), gate stepped in 10 mV (Siglent resolution)
from low to high V_SG and back. Each point: settle, then gate/drain voltage, N current readings (mean, std), Rigol CH1
readback. A jump with hysteresis at a fixed drain setpoint = device state change; no jump = artifact of the servo.
Uses pmos_iv.Bench for power sequencing, V_S0 and the safety guards.
"""
import argparse, json, os, sys, time
from datetime import datetime
import numpy as np
import pmos_iv as P

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='M8'); ap.add_argument('--polarity', default='pmos', choices=['pmos', 'nmos'])
ap.add_argument('--vsd', type=float, nargs='+', default=[0.60, 0.35])
ap.add_argument('--vsg-min', type=float, default=0.34); ap.add_argument('--vsg-max', type=float, default=0.53)
ap.add_argument('--navg', type=int, default=5); ap.add_argument('--hold', type=float, default=1.5)
ap.add_argument('--zotino', action='store_true', help='gate on ARTIQ Zotino ch0 (calibrated, nMOS only) instead of Siglent CH2')
ap.add_argument('--step', type=float, default=0.01, help='gate step (V); < 10 mV needs --zotino')
ap.add_argument('--cycles', type=int, default=1, help='up/down cycles per V_SD (keys get _c<n> when > 1)')
ap.add_argument('--iabort', type=float, default=0.015)
ap.add_argument('--out', default='/home/electron/data/cooldown_11072026/jump_test')
args = ap.parse_args()
VSD_MAX = 0.8 if args.polarity == 'pmos' else 0.9
if not (0 <= args.vsg_min < args.vsg_max <= 0.6) or any(not 0 < v <= VSD_MAX for v in args.vsd):
    sys.exit(f'V_SG range must be within [0, 0.6] V, V_SD in (0, {VSD_MAX}] V')
P.POL = args.polarity; P.QUIET = True
NMOS = args.polarity == 'nmos'
if args.zotino and not NMOS:
    sys.exit('--zotino: nMOS only (the pMOS gate must track VDD09 during power-up)')
if not (0.0005 <= args.step <= 0.05) or (args.step < 0.01 - 1e-9 and not args.zotino):
    sys.exit('--step must be in [0.5, 50] mV; below 10 mV (Siglent resolution) use --zotino')
Z = None
if args.zotino:
    from zotino_gate import ZotinoGate
    Z = ZotinoGate(); Z.set(0.0)                              # gate off before power-up


def gate_set(g):
    if Z is not None:
        Z.set(g)
    else:
        b.s_set(P.GATE_CH, g)

P.I_ABORT = args.iabort
P.VDD09_CC = round(np.ceil(P.I_ABORT / 0.01 - 1e-9) * 0.01 + 0.01, 2)
P.DRAIN_CC, P.DRAIN_OCP = round(P.I_ABORT + 0.005, 3), round(P.I_ABORT + 0.010, 3)
os.makedirs(args.out, exist_ok=True)
name = f'jump_{args.device}_{datetime.now():%m%d_%H%M%S}'
b = P.Bench(delay=args.hold)
res = {}


def save():
    np.savez(f'{args.out}/{name}.npz', VS0=b.vs0,
             meta=json.dumps(dict(vars(args), **({'zotino_gain': Z.gain, 'zotino_offset': Z.offset} if Z else {}))),
             **{f'{k}_{v}': np.array(r) for v, d in res.items() for k, r in d.items()})


try:
    b.meters(); b.power_up()
    if NMOS:
        b.vs0 = 0.0                                            # source grounded: V_GS = V_g, V_DS = V_d
    else:
        b.measure_vs0()
    for vsd in args.vsd:
        d = {'dir': [], 'g_set': [], 'Vg': [], 'Vd': [], 'I': [], 'I_std': [], 'rig_V': [], 't': [], 'cycle': []}
        res[f'{vsd:.2f}'] = d
        if NMOS:
            gate_set(0.0); b.wait_for(b.vg, 0.0, 0.01, 30)                           # off
            vdset = b.d_set(round(vsd, 3)); b.settle(b.vd, 0.6)
        else:
            b.s_set(P.GATE_CH, min(P.VDD09_SET + 0.01, 0.92)); b.settle(b.vg, 0.6)        # off
            vdset = b.d_set(round(b.vs0 - vsd, 3)); b.settle(b.vd, 0.6)
        P.log(f'V_SD {vsd}: drain setpoint fixed at {vdset:.3f} V (no servo)')
        # gate voltages: V_SG low -> high (gate falls) then back
        if NMOS:   # V_GS low -> high (gate rises) then back
            gs = np.round(np.arange(args.vsg_min, args.vsg_max + 1e-9, args.step), 4)
        else:
            gs = np.round(np.arange(round(b.vs0 - args.vsg_min, 2), b.vs0 - args.vsg_max - 1e-9, -0.01), 2)
        for direction, seq, cyc in [x for c in range(args.cycles) for x in (('up', gs if c == 0 else gs[1:], c), ('down', gs[::-1][1:], c))]:
            for g in seq:
                gate_set(g)
                if Z is None and b.vg() > g + 0.02:
                    b.wait_for(b.vg, g, 0.005, 30)
                vg = b.settle(b.vg); x = b.i(args.navg); vd = b.vd()
                b.guard(f'jump V_SD {vsd} gate {g}')
                for k, v in zip(d, (direction, g, vg, vd, float(np.mean(x)), float(np.std(x)),
                                    b.r_meas(P.DRAIN_CH)[0], time.time(), cyc)):
                    d[k].append(v)
                P.log(f'  c{cyc} {direction:4s} gate {g:.4f} (|V_GS| {abs(b.vs0 - vg):.3f}): drain {vd:.4f} V, '
                      f'I {np.mean(x)*1e3:8.4f} +- {np.std(x)*1e3:.4f} mA')
            save()
        if NMOS:
            b.d_set(0.0); b.wait_for(b.vd, 0.0, 0.01, 10)
        else:
            b.d_set(b.vs0); b.settle(b.vd, 0.5)
    save()
    if Z is not None:
        Z.set(0.0)
    b.shutdown()
except (P.Abort, Exception, KeyboardInterrupt) as e:
    P.log(f'ABORT: {type(e).__name__}: {e}')
    save()
    if Z is not None:
        try:
            Z.set(0.0)
        except Exception as e2:
            P.log(f'Zotino gate 0 failed: {e2}')
    b.shutdown()
    P.announce(f'{args.device} jump test aborted, {str(e)[:60]}', fail=True)
    raise
finally:
    with open(f'{args.out}/log_{name}.txt', 'w') as f:
        f.write('\n'.join(P.LOG) + '\n')
print('saved', f'{args.out}/{name}.npz')
