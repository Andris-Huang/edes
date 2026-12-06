"""M8 leak diagnostic (11/06/2026): 2.7 mA S->D with the gate at 0.91 V (off). Same wiring/safety as pmos_iv.py."""
import time, json
import numpy as np
import pmos_iv as P

P.I_ABORT, P.VDD09_CC, P.DRAIN_CC, P.DRAIN_OCP = 0.035, 0.05, 0.040, 0.045
OUT = '/home/electron/data/xtor_IV_RT_11052026'
b = P.Bench(delay=0.9)
rows = []


def pt(tag, dset, gset):
    d = b.settle(b.vd, 0.9); g = b.vg(); i = b.i(5).mean()
    b.guard(tag)
    rows.append(dict(tag=tag, drain_set=dset, gate_set=gset, drain=d, gate=g, I=float(i)))
    P.log(f'  {tag}: gate {g:.3f} V, drain set {dset:.2f} meas {d:.4f} V, |I| {abs(i)*1e3:.4f} mA '
          f'(I {i*1e3:+.4f}, + = S->D)')


try:
    b.meters()
    try:
        b.power_up()
    except P.Abort as e:
        if 'does not follow Rigol' not in str(e):
            raise
        P.log(f'(drain check skipped for the diagnostic: {e})')
    b.isign = -1.0                                   # from M7: S->D conduction reads negative on the Keithley
    for dset in (0.10, 0.30, 0.50):
        b.r_set(P.DRAIN_CH, dset, 0.85)
        pt(f'gate 0.91 (off), drain {dset:.2f}', dset, 0.91)
    for gset in (0.80, 0.70, 0.60, 0.50):
        b.s_set(P.GATE_CH, gset); b.wait_for(b.vg, gset, 0.01, 30)
        pt(f'gate {gset:.2f}, drain 0.50', 0.50, gset)
    b.s_set(P.GATE_CH, 0.91); b.settle(b.vg, 1.0)
    pt('gate back to 0.91, drain 0.50', 0.50, 0.91)
except Exception as e:
    P.log(f'ABORT: {type(e).__name__}: {e}')
finally:
    json.dump(rows, open(f'{OUT}/m8_gate_diag.json', 'w'), indent=1)
    b.shutdown()
    with open(f'{OUT}/log_m8_gate_diag_{time.strftime("%H%M%S")}.txt', 'w') as f:
        f.write('\n'.join(P.LOG) + '\n')
