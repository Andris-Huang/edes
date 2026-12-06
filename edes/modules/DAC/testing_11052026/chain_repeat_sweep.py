"""11/06 cryo-DAC (still RT): finish the wiring check, scan-chain repeatability, VDD09 sweep.
    python chain_repeat_sweep.py [--clk 1e3] [--repeat 100] [--nsweep 10] [--skip-wiring]

  1. wiring  CH1 (VDD09) 0.2 -> 0.9 V, CH2 (VDD18) 0.2 -> 1.0 V reading ch0 (Keithley 2701) at codes
             0 / 0x8000 / 0xFFFF; codes are loaded even though the chain garbles them. Then CH2 off.
  2. repeat  same random pattern (seed 11, the check pattern) loaded N_REPEAT times at SCAN_CLK, CH2 off.
             Readback i (i >= 1) is that pattern after one pass through the chain.
  3. sweep   VDD09 V_LO -> V_HI in 10 mV steps, CH2 off; at each step N_SWEEP fresh random patterns
             (each readback compared with the pattern loaded before it).
Then pins low, supplies off. Everything goes to /home/electron/data/DAC_11062026/.
"""
import argparse, os, time
import numpy as np
import cryo_dac as d

V_LO, V_HI = 0.60, 1.00


def main(SCAN_CLK, N_REPEAT, N_SWEEP, wiring):
    OUT = d.DATA + f'chain_repeat_sweep_{SCAN_CLK/1e3:g}kHz.npz'
    assert not d.is_on(d.CORE) and not d.is_on(d.DAC), 'start with both outputs off'
    assert d.status() >> 2 & 3 == 1, 'SPD3303X-E not in independent mode'
    d.configure(d.CORE, 0.2)
    d.configure(d.DAC, 0.0)
    fpga = d.attach(configure_fpga=True)            # supplies off: safe to (re)load the bitfile
    dmm = d.open_dmm(1)
    res = {'scan_clk': SCAN_CLK}
    try:
        d.ramp(d.CORE, [0.2, 0.4, 0.6, 0.8, 0.9], fpga)
        fpga.board.set_en_mode('shift')
        fpga.board.static(None)
        if wiring:
            print('--- 1. wiring: CH1 ramp, then CH2 ramp reading ch0')
            print('scan_clk', fpga.board.set_scan_clk(1e3), 'Hz')

            def ch0_codes():
                vals = []
                for W in (0x0000, 0x8000, 0xFFFF):
                    fpga.binary[:] = [0] * 128
                    fpga.set_code(0, W)
                    fpga.send()
                    time.sleep(1.0)
                    vals.append(np.mean([dmm.read() for _ in range(3)]))
                return tuple(vals)

            res['ch2_ramp'] = np.array(d.ramp(d.DAC, [0.2, 0.4, 0.6, 0.8, 0.9, 1.0], fpga, each=ch0_codes))
            for r in res['ch2_ramp']:
                print(f'  CH2 {r[0]:.2f} V (reads {r[3]:.3f} V): ch0 0x0000 {r[5]*1e3:8.3f} mV, '
                      f'0x8000 {r[6]*1e3:8.3f} mV, 0xFFFF {r[7]*1e3:8.3f} mV')
            fpga.binary[:] = [0] * 128
            fpga.send()
            d.psu.output_off(d.DAC)
            d.setpoint[d.DAC] = 0.0
            d.set_voltage(d.DAC, 0.0)
            time.sleep(1.0)
            d.check_psu('CH2 off', fpga)
            np.savez(OUT, **res)

        print(f'--- 2. repeat: same random pattern x{N_REPEAT}, CH1 0.90 V, CH2 off')
        print('scan_clk', fpga.board.set_scan_clk(SCAN_CLK), 'Hz')
        pat = np.random.default_rng(11).integers(0, 2, 128)
        d.shift(fpga, np.zeros(128, int))
        t0 = time.time()
        back = []
        for i in range(N_REPEAT + 1):
            back.append(d.shift(fpga, pat))
            if i % 50 == 0:
                d.check_psu(f'repeat {i}', fpga)
        back = np.array(back[1:])
        dt = (time.time() - t0) / (N_REPEAT + 1)
        res.update(repeat_pattern=pat, repeat_back=back, repeat_s_per_load=dt)
        uniq, counts = np.unique(back, axis=0, return_counts=True)
        errs = (back != pat).sum(1)
        print(f'  {dt*1e3:.0f} ms per load; {len(uniq)} distinct readbacks out of {N_REPEAT}; '
              f'most common x{counts.max()}; errors/128 mean {errs.mean():.1f} min {errs.min()} max {errs.max()}')
        print(f'  bits that ever differ between repeats: {(back.std(0) > 0).sum()} / 128')
        np.savez(OUT, **res)

        print(f'--- 3. sweep VDD09 {V_LO:.2f} -> {V_HI:.2f} V, 10 mV steps, {N_SWEEP} random patterns each, CH2 off')
        volts = np.r_[np.round(np.arange(0.91, V_HI + 1e-9, 0.01), 2), np.round(np.arange(0.90, V_LO - 1e-9, -0.01), 2)]
        rng = np.random.default_rng(6)
        sw_v, sw_vread, sw_err = [], [], []
        for v in volts:
            d.set_voltage(d.CORE, v)
            time.sleep(1.0)
            t1 = time.time()                         # the Siglent can't sink: wait for the rail to come down
            while abs(d.measure(d.CORE)[0] - v) > 0.003 and time.time() - t1 < 15:
                time.sleep(0.3)
            out = d.check_psu(f'VDD09 {v:.2f} V', fpga)
            prev = rng.integers(0, 2, 128)
            d.shift(fpga, prev)
            e = []
            for _ in range(N_SWEEP):
                p = rng.integers(0, 2, 128)
                e.append(int((d.shift(fpga, p) != prev).sum()))
                prev = p
            sw_v.append(v); sw_vread.append(out[d.CORE][0]); sw_err.append(e)
            print(f'  VDD09 {v:.2f} V: errors/128 mean {np.mean(e):5.1f}  min {min(e):3d}  max {max(e):3d}')
            res.update(sweep_v=np.array(sw_v), sweep_vread=np.array(sw_vread), sweep_err=np.array(sw_err))
            np.savez(OUT, **res)
        fpga.binary[:] = [0] * 128
        fpga.send()
    except BaseException as e:
        d.shutdown(fpga)
        np.savez(OUT, **res)
        d.announce(f'DAC chain sweep aborted, {type(e).__name__}', fail=True)
        raise
    d.shutdown(fpga)
    d.check_psu('powered down')
    print('saved', OUT)
    best = int(np.argmin(np.mean(sw_err, 1)))
    d.announce(f'DAC chain sweep succeeded, fewest errors {np.mean(sw_err[best]):.0f} of 128 '
               f'at {sw_v[best]*1000:.0f} millivolts')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clk', type=float, default=1e4)
    ap.add_argument('--repeat', type=int, default=1000)
    ap.add_argument('--nsweep', type=int, default=40)
    ap.add_argument('--skip-wiring', action='store_true')
    a = ap.parse_args()
    os.makedirs(d.DATA, exist_ok=True)
    main(a.clk, a.repeat, a.nsweep, not a.skip_wiring)
