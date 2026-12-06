"""step response of the Siglent outputs seen by the pad meters (rails up, low levels only)"""
import sys, time, json
import numpy as np
import iv_meas as M

out = M.OUT_DEFAULT
b = M.Bench()
res = {}
try:
    b.config_meters(nplc=0.02)
    b.ag.write('VOLT:DC:ZERO:AUTO OFF'); b.kg.write(':SENS:VOLT:DC:AVER:STAT OFF')
    b.rails_up(); b.bias_on()

    def series(meter, T=4.0):
        t0 = time.time(); t, v = [], []
        while time.time() - t0 < T:
            v.append(meter()); t.append(time.time() - t0)
        return np.array(t), np.array(v)

    for name, ch, val, meter in [('drain 0->0.1', M.DRAIN, 0.10, b.vd), ('drain 0.1->0', M.DRAIN, 0.0, b.vd),
                                 ('gate 0->0.3', M.GATE, 0.30, b.vg), ('gate 0.3->0', M.GATE, 0.0, b.vg)]:
        time.sleep(1)
        b.s_set(ch, val)
        t, v = series(meter)
        res[name] = dict(t=t.tolist(), v=v.tolist())
        idx = [np.argmin(abs(t - x)) for x in (0.05, 0.2, 0.5, 1, 2, 3.9)]
        M.log(f'{name}: ' + ', '.join(f'{t[k]:.2f}s {v[k]*1e3:.1f}mV' for k in idx) + f' ({len(t)/4:.0f} S/s)')
        M.log(f'   drain {b.vd()*1e3:.1f} mV gate {b.vg()*1e3:.1f} mV I {b.i_raw()*1e6:.2f} uA')
    json.dump(res, open(f'{out}/probe_step.json', 'w'))
finally:
    b.all_off()
