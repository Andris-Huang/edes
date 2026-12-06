"""
AC electrochemical etching of a tungsten field-emission tip with the Rigol DG1032Z.

Run from a terminal (needs the keyboard):
    python etch_tip.py fixed --vpp 10        # calibration: constant Vpp, press Enter when the end drops
    python etch_tip.py ramp --t10 93         # programmed ramp, Enter on drop -> polish -> off
    python etch_tip.py linear --va 6 --vb 3 --t-ramp 120  # linear va -> vb, then hold vb until drop
    python etch_tip.py fixed --dc                 # DC instead of 1 kHz sine (level --vdc, default +1.6 V)
    python etch_tip.py urso [--dc]                # D'Urso two-phase recipe translated to 0.1 mm (see urso_profile)
    python etch_tip.py urso60                     # D'Urso absolute timing (~5' + ~4') at 60 Hz; n + Enter = next step
--dc works in every mode: profile values are then DC volts (AWG centre pin vs shield) instead of Vpp.

Ctrl-C at any time turns the output off. Every run is appended to LOG_FILE.

The tip kept is the piece that DROPS (it is disconnected at the moment of fracture,
so its apex is set by the neck radius at the snap; no polish acts on it). Defaults
therefore turn the output off at the drop with no polish (--t-polish > 0 only
polishes the stub left on the wire).

Scaling 0.25 mm -> 0.1 mm wire: at a given voltage the current density at the
meniscus is about the same, so the time to etch through scales with the radius,
t(0.1 mm) ~ 0.4 * t(0.25 mm). Old data at 0.25 mm: 10 Vpp dropped at 3'52",
so the prediction at 0.1 mm was T10 ~ 93 s; measured 2026-10-31: T10 = 17.4 s
(etch rate ~5x the 0.25 mm one, 1 kHz, CH1).

Ramp = Urso two-phase scheme (bulk at high drive until "mostly etched", then a
quick step down to a ~10x lower current and hold until the drop; Urso: 350 mA
~5', 35 mA ~4') with times as fractions of T10, so a measured T10 rescales it.
--v-mid adds an optional intermediate step (the old A6/A7 10 V / 5 V / 3.5 V recipe).
"""
import argparse
import csv
import os
import threading
import time
from datetime import datetime

import numpy as np

from edes.experiments.devices.base import RigolDG1032Z

ADDR = 'TCPIP::192.168.169.182::INSTR'
CH = 1
FREQ = 1e3            # Hz, sine, HighZ load
VPP_MAX = 20.0        # DG1032Z limit into HighZ
VDC_MAX = 10.0        # |DC level| limit into HighZ
LOG_FILE = '/home/electron/data/tip_etch_10302026/etch_log.csv'


def ramp_profile(t10, v_bulk=10.0, v_fine=3.5, f_bulk=0.8, v_mid=None, f_mid=1.3, t_slew=5.0):
    """Breakpoints (t [s], Vpp), linearly interpolated, last value held until drop.
    Bulk hold f_bulk*T10, slew t_slew to v_fine (via v_mid for f_mid*T10 if given)."""
    t1 = f_bulk * t10
    prof = [(0, v_bulk), (t1, v_bulk)]
    if v_mid is not None:
        prof += [(t1 + t_slew, v_mid), (t1 + t_slew + f_mid * t10, v_mid)]
    return prof + [(prof[-1][0] + t_slew, v_fine)]


# D'Urso (thesis App. A): 0.018 in rod, 0.2 in immersed, AC (variac), 350 mA ~5' until mostly
# etched, then 35 mA until the drop (~4'). With rate ~ current, phase 2 (1/10 rate for 4') is
# worth 0.4' of phase 1, so phase 1 removes 93 % at a radial rate 0.71 um/s. Same current density
# on 0.1 mm wire -> same radial rate -> full etch-through at the phase-1 level in 71 s. Our
# drop-time fits (t ~ V^-n) give the levels: phase 1 at t_full = 71 s, phase 2 at 10x lower rate.
URSO = {  # waveform: (v1, v2) from the 0.1 mm fits as of 11/03
    'sine': (6.15, 2.2),    # Vpp, 1 kHz. v1 from fixed runs (n=2.88). v2: A4+A3 give t_full 71 s @6.15 (as
                            # predicted) but 181 s @2.95 (not 710): 2.95 too fast -> 2.2 for ~140 s phase 2
    'DC': (2.19, 1.12),     # V: 84 s @2.08, 192/225 s @1.6 -> n = 3.43; phase 2 140/118/119 s (A7/A6/A5-bent), 1.09 V no different
}
T_FULL_URSO = 71.0
# phase-1 time as a fraction of T_FULL_URSO. sine: same 47.6 s phase 1 left 54.5 s @2.95 Vpp (A3)
# but only 14.5 s @2.2 Vpp (A2) -> AC phase 1 scatters a lot (bubbles?); 0.55 (39 s) for margin
F1 = {'sine': 0.55, 'DC': 0.8}
N_FIT = {'sine': 2.95, 'DC': 3.43}  # drop time ~ V^-n


def urso_profile(v1, v2, f1=0.8, t_slew=5.0, t2_max=300.0, f_rescue=1.3, t_rescue=120.0,
                 stretch=1.0, n=3.43):
    """Phase 1 at v1 for f1*T_FULL_URSO (0.8 instead of D'Urso's 0.93: our drop-time scatter is
    ~15 %, so 0.93 would often drop in phase 1), slew to v2 and hold (expected drop ~2.4 min).
    If no drop after t2_max at v2, ramp to f_rescue*v2 over t_rescue in case v2 has stalled.
    stretch > 1 slows both phases by that factor (lower current density, same 10:1 ratio):
    times x stretch, both levels x stretch^(-1/n). stretch ~4.5 = D'Urso's absolute ~9 min."""
    v1, v2 = (round(v * stretch ** (-1 / n), 3) for v in (v1, v2))
    t1 = f1 * T_FULL_URSO * stretch
    t2 = t1 + t_slew + t2_max * stretch
    return [(0, v1), (t1, v1), (t1 + t_slew, v2), (t2, v2), (t2 + t_rescue, round(f_rescue * v2, 2))]


def urso60_profile(v1=2.3, v2=2.2, t1=300.0, t_slew=5.0, t2_max=360.0, v_rescue=2.8, t_rescue=120.0):
    """D'Urso's absolute timing (350 mA ~5', then 35 mA until the drop ~4') at 60 Hz, as the
    variac. No 60 Hz calibration yet, levels from the 1 kHz data: full etch-through in ~5.4' at
    1 kHz needs ~3.75 Vpp; 3.5 Vpp because 60 Hz likely etches faster (less capacitive current).
    Switch to v2 by eye with 'n' when the neck is mostly etched (his criterion), else at t1.
    v2 2.4 Vpp (1.2 V peak): 2.2 Vpp @1 kHz nearly stalled (A2), DC etched down to ~1.1 V.
    No drop after t2_max at v2 -> ramp to v_rescue over t_rescue.
    A1 (3.5 Vpp): neck looked mostly etched at 248 s ('n'), dropped 15 s into 2.4 Vpp -> 60 Hz
    ~1.2x faster than predicted and the by-eye switch left too little. Now 3.0 Vpp (by-eye point
    ~6.5') with the timed switch at 5' leaving ~25 % for 2.4 Vpp (~3' expected).
    A0 (3.0 Vpp): dropped at 231 s, still in phase 1, earlier than A1 at 3.5 Vpp -> drop time
    barely depends on V here (or scatter dominates). Now 2.6 Vpp for 3', then 2.2 Vpp, so the
    drop happens at the low level whatever the V dependence is.
    For D'Urso's ~9' (5' + 4'): 2.3 Vpp for 5', then 2.2 Vpp. With t ~ V^-3 (1 kHz and DC) this
    leaves ~40 % for phase 2 (~4'), total ~9'; weaker V dependence -> ~6', stronger -> ~12'.
    The window is narrow at 60 Hz: 2.2 Vpp is near the stall level, 3 Vpp cuts in ~4'."""
    t2 = t1 + t_slew + t2_max
    return [(0, v1), (t1, v1), (t1 + t_slew, v2), (t2, v2), (t2 + t_rescue, v_rescue)]


def vpp_at(t, profile):
    ts, vs = zip(*profile)
    return float(np.interp(t, ts, vs))


def wait_for_enter(event, skips):
    """Enter = drop. 'n' + Enter = jump to the next profile breakpoint (D'Urso: switch to the
    low current when the neck looks mostly etched)."""
    while True:
        if input().strip().lower() == 'n':
            skips.append(True)
        else:
            event.set()
            return


def log_run(row):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    rows = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, newline='') as f:
            rows = list(csv.DictReader(f))
    with open(LOG_FILE, 'w', newline='') as f:   # rewritten so a new column keeps old rows aligned
        w = csv.DictWriter(f, fieldnames=list(row), restval='', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows + [row])


def run(profile, v_polish, t_polish, note, mode, ch=CH, dc=False, label='', freq=FREQ, dt=0.5):
    unit = 'V DC' if dc else 'Vpp'
    for _, v in profile:
        assert (0 < abs(v) <= VDC_MAX) if dc else (0 < v <= VPP_MAX), f'{v} {unit} out of range'
    awg = RigolDG1032Z(ADDR, channel=ch)
    awg.output_off()
    if dc:
        awg.set_dc(profile[0][1])
        set_level = awg.set_dc_level
    else:
        awg.set_sine(freq, profile[0][1])
        set_level = awg.set_vpp
    errs = awg.get_errors()
    assert not errs, errs

    dropped, skips, t_skips = threading.Event(), [], []
    threading.Thread(target=wait_for_enter, args=(dropped, skips), daemon=True).start()
    print(f'{label} Profile (t s, {unit}):', [(round(t, 1), v) for t, v in profile])
    print('>>> Output ON. Enter = end dropped. n + Enter = go to the next step now. Ctrl-C = output off.')

    # set_sine/set_dc already programmed profile[0]: no level write right after ON
    t_drop, t_final, v_drop, v_set = None, None, None, round(profile[0][1], 2)
    offset = 0.0   # profile time = clock time + offset ('n' skips ahead)
    try:
        # Remote ON alone sometimes reads back ON with no signal at the BNC, while a
        # front-panel OFF -> ON cycle always starts the etch; do the same cycle here.
        time.sleep(0.5)
        awg.output_on()
        time.sleep(0.3)
        awg.output_off()
        time.sleep(0.3)
        awg.output_on()
        t0 = time.time()
        print(f'    AWG readback CH{ch}: output {awg.query(f":OUTPut{ch}?").strip()}, '
              f'{awg.query(f":SOURce{ch}:APPLy?").strip()}, load {awg.query(f":OUTPut{ch}:IMPedance?").strip()}')
        while not dropped.is_set():
            t = time.time() - t0
            if skips:
                skips.clear()
                ahead = [bt for bt, _ in profile if bt > t + offset]
                if ahead:
                    t_skips.append(round(t, 1))
                    offset = ahead[0] - t
                    print(f'\n>>> Skipped to the next step at t = {t:.1f} s')
            v = round(vpp_at(t + offset, profile), 2)
            if v != v_set:
                set_level(v)
                v_set = v
            print(f'\r  t = {int(t // 60)}\'{t % 60:04.1f}"   {v_set:5.2f} {unit} ', end='', flush=True)
            dropped.wait(dt)
        t_drop, v_drop = time.time() - t0, v_set
        awg.output_off()
        t_final = t_drop + offset - max(t for t, _ in profile if t <= t_drop + offset)
        print(f'\n>>> Dropped at {int(t_drop // 60)}\'{t_drop % 60:04.1f}" ({t_drop:.1f} s) at {v_drop} {unit}'
              f', {t_final:.1f} s after the last profile breakpoint')
        if t_polish > 0:
            set_level(v_polish)
            awg.output_on()
            print(f'>>> Polish {v_polish} {unit} for {t_polish} s')
            time.sleep(t_polish)
    except KeyboardInterrupt:
        print('\n>>> Aborted')
    finally:
        awg.output_off()
        print('>>> Output OFF')
        awg.close()

    log_run(dict(time=datetime.now().isoformat(timespec='seconds'), label=label, mode=mode, ch=ch,
                 waveform='DC' if dc else 'sine', freq_Hz=0 if dc else freq,
                 profile=profile, t_drop_s=None if t_drop is None else round(t_drop, 1),
                 vpp_at_drop=v_drop,
                 t_in_final_s=None if t_drop is None else round(t_final, 1), v_polish=v_polish if t_drop else None,
                 t_polish_s=t_polish if t_drop else None,
                 skips_at_s=' '.join(map(str, t_skips)), note=note))
    print(f'Logged to {LOG_FILE}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    pf = sub.add_parser('fixed', help='constant Vpp until drop (calibration)')
    pf.add_argument('--vdc', type=float, default=1.6, help='DC level with --dc [V]; 2.08 V gave 84 s (11/03), 1.6 V aims at ~3-4 min')
    pf.add_argument('--vpp', type=float, default=4.15)  # 0.1 mm: ~232 s = old 0.25 mm drop at 10 Vpp (fit 11/03)
    pr = sub.add_parser('ramp', help='programmed ramp, then polish')
    pr.add_argument('--t10', type=float, required=True,
                    help='drop time at the bulk voltage [s] for THIS wire (0.1 mm: 17.4 s @10 Vpp, ~155 s @5 Vpp)')
    pr.add_argument('--v-bulk', type=float, default=10.0)
    pr.add_argument('--v-fine', type=float, default=3.5)
    pr.add_argument('--f-bulk', type=float, default=0.8, help='bulk hold as a fraction of T10')
    pr.add_argument('--v-mid', type=float, default=None, help='optional intermediate step')
    pr.add_argument('--f-mid', type=float, default=1.3, help='mid hold as a fraction of T10')
    pl = sub.add_parser('linear', help='linear ramp va -> vb over t-ramp, then hold vb until drop')
    # defaults from 0.1 mm data (10 Vpp 17.4 s, 5 Vpp 128 s -> t ~ V^-2.9): ~75% etched
    # by the end of the ramp, predicted drop ~4 min (~2 min of the hold at vb)
    pl.add_argument('--va', type=float, default=6.0, help='start Vpp')
    pl.add_argument('--vb', type=float, default=3.0, help='end Vpp, held until drop')
    pl.add_argument('--t-ramp', type=float, default=120.0, help='ramp duration [s]')
    pu = sub.add_parser('urso', help="D'Urso two-phase recipe translated to 0.1 mm wire")
    pu.add_argument('--v1', type=float, default=None, help='phase-1 level (default from URSO table)')
    pu.add_argument('--v2', type=float, default=None, help='phase-2 level (default from URSO table)')
    pu.add_argument('--f1', type=float, default=None, help="phase-1 time as a fraction of 71 s (default F1 table; D'Urso: 0.93)")
    pu.add_argument('--t2-max', type=float, default=300.0, help='hold at v2 before the rescue ramp [s]')
    pu.add_argument('--stretch', type=float, default=1.0,
                    help="slow both phases by this factor (D'Urso current density = 1; his ~9 min = 4.5)")
    pu6 = sub.add_parser('urso60', help="D'Urso absolute timing (~5' + ~4') at 60 Hz sine")
    pu6.add_argument('--v1', type=float, default=2.3, help='phase-1 Vpp')
    pu6.add_argument('--v2', type=float, default=2.2, help='phase-2 Vpp')
    pu6.add_argument('--t1', type=float, default=300.0, help="phase-1 time [s] unless switched with 'n'")
    pu6.add_argument('--t2-max', type=float, default=360.0, help='hold at v2 before the rescue ramp [s]')
    pu6.add_argument('--v-rescue', type=float, default=2.8)
    for sp in (pf, pr, pl, pu, pu6):
        sp.add_argument('--freq', type=float, default=FREQ, help="sine frequency [Hz] (D'Urso variac: 60)")
        sp.add_argument('--v-polish', type=float, default=1.5)
        sp.add_argument('--t-polish', type=float, default=0.0, help='polishes the stub on the wire, not the dropped tip')
        sp.add_argument('--ch', type=int, default=CH, choices=(1, 2), help='AWG output channel')
        sp.add_argument('--dc', action='store_true', help='DC output; all voltages are then DC volts')
        sp.add_argument('--label', default='', help='tip label, e.g. B4')
        sp.add_argument('--note', default='', help='e.g. grease / immersion depth')
    a = p.parse_args()

    if a.mode == 'fixed':
        prof = [(0, a.vdc if a.dc else a.vpp)]
    elif a.mode == 'urso60':
        prof = urso60_profile(a.v1, a.v2, a.t1, t2_max=a.t2_max, v_rescue=a.v_rescue)
        if a.freq == FREQ:
            a.freq = 60.0
    elif a.mode == 'urso':
        v1, v2 = URSO['DC' if a.dc else 'sine']
        f1 = a.f1 or F1['DC' if a.dc else 'sine']
        prof = urso_profile(a.v1 or v1, a.v2 or v2, f1, t2_max=a.t2_max, stretch=a.stretch,
                            n=N_FIT['DC' if a.dc else 'sine'])
    elif a.mode == 'linear':
        prof = [(0, a.va), (a.t_ramp, a.vb)]
    else:
        prof = ramp_profile(a.t10, a.v_bulk, a.v_fine, a.f_bulk, a.v_mid, a.f_mid)
    run(prof, a.v_polish, a.t_polish, a.note, a.mode, a.ch, a.dc, a.label, a.freq)
