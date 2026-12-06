"""Unit-cell R of the 16-bit R-2R cryo-DAC from the VDD18 supply current, and R(T) during the warmup (2026-11-20).

Scheme: VDD18 is the reference of all 8 voltage-mode R-2R ladders. With every 2R leg switched to GND (all codes 0)
the ladders draw nothing, so I(0) = background (leakage, buffer, ESD). For a code word the ladders add
    I(codes) - I(0) = VDD18 / R * G,   G = sum over channels of g(code_ch)      (r2r_model.g, exact nodal solve)
e.g. g(0x8000) = 1/4, g(0x4000) = 5/16, g(0xAAAA) = 1.778. Several code words -> least-squares 1/R, and the
ratios Delta I(A) / Delta I(B) = G_A / G_B test the model (independent of R). R includes the switch on-resistance.
Only even codes on ch0 (flushed load, see FPGA.send).

    python rvt.py quick              # one point now, codes stepped up gradually, prints R per code word
    python rvt.py warmup [--step 4]  # VDD18 held at V_HOLD = 1.5 V (power up first: dp822_check.py 1.5); every 4 K a
                                     # code-step point (R0, series Rs), HOLD_WORD logged continuously in between.
                                     # 11/20: the 'dead chain' was an unconfigured XEM7001 (IsFrontPanelEnabled False).
    python rvt.py cooldown [--step 4] [--t-end 4]   # the same, reversed (11/24): points every 4 K going down, own folder
                                     # /home/electron/data/DAC_11242026/rvt_cool/, plot vs the warmup reference.

Supplies: DP822A CH1 = VDD09 0.9 V, CH2 = VDD18 1.8 V setpoint (left as set by dp822_check.py); Keithley 2100 in series
with VDD18 (DC current, 10 mA range, reads negative). Watchdog: CC mode / OVP-OCP trip / |I18| >= 4.5 mA / CH1 < 0.85 V
-> pins low, CH2 off, CH1 off, spoken --fail announcement. Data: /home/electron/data/DAC_11202026/rvt/
"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, '/home/electron/edes')
import numpy as np
import pyvisa
from r2r_model import g

OUT = '/home/electron/data/DAC_11202026/rvt/'
I18_MAX = 4.5e-3
I18_PLAN = 3.5e-3            # never load a word predicted to draw more than this
NREAD = 8
NPOINT = 32          # readings per current at a 4 K point (noise -> error bars)
NPOLL = 16           # readings per continuous poll

rm = pyvisa.ResourceManager()
psu = rm.open_resource('USB0::6833::3601::DP8L251900013::0::INSTR'); psu.timeout = 5000
dmm = rm.open_resource('USB0::1510::8448::1243106::0::INSTR'); dmm.timeout = 10000
fpga = None
LOG = None
LAST = None          # the 128 bits believed to be in the scan chain (None = unknown)


def q(c):
    return psu.query(c).strip()


def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + '\n'); LOG.flush()


def announce(text, fail=False):
    try:
        subprocess.Popen([os.path.expanduser('~/.claude/announce.sh')] + (['--fail'] if fail else []) + [text])
    except Exception:
        pass


def all_off(why):
    try:
        if fpga is not None:
            fpga.board.static(0, 0, 0)
    except Exception as e:
        log('pins low failed:', e)
    psu.write(':OUTP CH2,OFF'); time.sleep(0.3); psu.write(':OUTP CH1,OFF')
    log('ABORT:', why, '| outputs', q(':OUTP? CH1'), q(':OUTP? CH2'))
    announce(f'DAC R versus T aborted, {why}', fail=True)
    sys.exit(1)


def i18(n=NREAD):
    """VDD18 current (A, positive = drawn by the chip), mean and std of n readings."""
    r = SIGN * np.array([dmm_read() for _ in range(n)])
    return r.mean(), r.std()


def dmm_read():
    """One Keithley reading; a timeout (11/24: first READ? after CONF -> -410 Query INTERRUPTED) gets a device
    clear and up to 2 retries before it propagates (-> all_off)."""
    for attempt in range(3):
        try:
            return float(dmm.query(':READ?'))
        except pyvisa.errors.VisaIOError as e:
            if attempt == 2:
                raise
            log(f'Keithley read timeout ({e.abbreviation}), clear + retry')
            try:
                dmm.clear()
            except Exception:
                pass
            time.sleep(1.0)


SIGN = -1            # Keithley leads reversed (11/20); cooldown() measures it (11/24: leads turned, SIGN = +1)
R_REF = None         # (R0, Rs, I0) of the last good point: expected currents for the load check (cooldown)
LOAD_TOL = 0.02      # a load is wrong if its dI is off by more than 2 % (+ ZERO_TOL) from the expectation
ZERO_TOL = 8e-6      # A; noise of a 32-reading mean ~1 uA
RB = 'ok'            # scan_out state of the last load: ok / stuck1 / stuck0


def psu_state():
    s = {}
    for ch in ('CH1', 'CH2'):
        v, i, _ = (float(x) for x in q(f':MEAS:ALL? {ch}').split(','))
        s[ch] = dict(v=v, i=i, mode=q(f':OUTP:MODE? {ch}'), on=q(f':OUTP? {ch}'),
                     trip=q(f':OUTP:OVP:QUES? {ch}') == 'YES' or q(f':OUTP:OCP:QUES? {ch}') == 'YES')
    return s


def watchdog(stage):
    s = psu_state()
    for ch in ('CH1', 'CH2'):
        if s[ch]['on'] != 'ON':
            all_off(f'{ch} output found off at {stage}')
        if s[ch]['mode'] == 'CC' or s[ch]['trip']:
            all_off(f'{ch} in current limit or tripped at {stage}')
    if s['CH1']['v'] < 0.85:
        all_off(f'VDD09 collapsed to {s["CH1"]["v"]:.3f} V at {stage}')
    if s['CH2']['v'] > 1.9:
        all_off(f'VDD18 {s["CH2"]["v"]:.3f} V above 1.9 V at {stage}')
    i, _ = i18(2)
    if abs(i) >= I18_MAX:
        all_off(f'VDD18 current {i*1e3:.2f} mA at {stage}')
    return s, i


def attach():
    """Attach to the already-configured FPGA (no reprogramming: the chip is powered)."""
    global fpga
    from FPGA import FPGA
    fpga = FPGA(configure=False)
    fpga.board.set_en_mode('shift')
    fpga.board.set_scan_clk(1e3)
    fpga.board.static(None)


def _shift_read(bits):
    fpga.binary[:] = [int(b) for b in bits]
    fpga._shift()
    return np.array([int(c) for c in ''.join(fpga.read())])


def load(codes):
    """codes: 8 ints, channel 0..7 (ch0 even). Flushed load (= FPGA.send(flush=True)) with a scan_out check:
    the zero flush pushes the chain contents out of scan_out, so they must equal the word loaded last time
    (else that word was not what the DAC showed); the word shift must then return the flushed zeros.
    Returns (bit errors of the previous word or None if unknown, ones returned by the flush).
    Sets RB: 'stuck1' (flush readback >= READBACK_DEAD ones) / 'stuck0' (both readbacks all zeros although the chain
    held >= 4 ones: scan_out stuck low, seen 11/24 at RT) / 'ok'. point() keeps stuck loads as unverified."""
    global LAST, RB
    assert len(codes) == 8 and codes[0] % 2 == 0
    for ch, c in enumerate(codes):
        fpga.set_code(ch, c)
    w = np.array(fpga.binary, dtype=int)
    back_prev = _shift_read(np.zeros(128, int))
    back_zero = _shift_read(w)
    fpga.latch()
    e_prev = None if LAST is None else int((back_prev != LAST).sum())
    # 11/24 at RT scan_out flips between stuck high and stuck low even within one load: a readback that is
    # CONSTANT over the 128 bits where the expected bits are mixed = dead line (unverified), only a non-constant
    # wrong readback is a real bit error (dropped by point()).
    flush_const = LAST is not None and back_prev.min() == back_prev.max() and int((back_prev != LAST).sum()) >= 4
    if back_zero.sum() >= READBACK_DEAD or (flush_const and back_prev[0] == 1):
        RB = 'stuck1'
    elif flush_const:
        RB = 'stuck0'
    else:
        RB = 'ok'
    LAST = w
    return e_prev, int(back_zero.sum())


def G(codes):
    return sum(g(c) for c in codes)


def word(name):
    """Named code words: 'zero', 'all:0x8000', 'ch0:0xAAAA'."""
    if name == 'zero':
        return [0] * 8
    where, c = name.split(':')
    c = int(c, 16)
    return [c] * 8 if where == 'all' else [c if ch == int(where[2:]) else 0 for ch in range(8)]


def point(words, adaptive=False, after='zero'):
    """Zero, each word, zero again, then `after` loaded (it verifies the last zero); returns dict with currents,
    R per word and the least-squares R. A load whose scan_out readback (at the next load) or flush readback
    mismatches is ignored (its current -> NaN)."""
    res = dict(t=time.time())
    s, _ = watchdog('point start')
    bad, last = {}, [None]

    res['unverified'] = 0
    res['n_hi'] = res['n_lo'] = 0

    def ld(label, codes):
        e_prev, e_zero = load(codes)
        if RB != 'ok':
            # the flush readback must be the zeros just shifted in: (nearly) all ones = scan_out stuck high
            # (seen 11/21 at 284 K, loads still correct from the currents), or constant 0 = stuck low (11/24)
            # -> cannot verify, keep the load
            res['unverified'] += 1
            res['n_hi' if RB == 'stuck1' else 'n_lo'] += 1
            e_prev = e_zero = 0
        if last[0] is not None and e_prev:
            bad[last[0]] = f'scan_out readback {e_prev}/128 bits differ'
        if last[0] is None:
            res['prev_err'] = e_prev            # the word held before this point (None = unknown)
        if e_zero:
            bad[label] = f'flush readback returned {e_zero} ones'
        last[0] = label

    def checked(label, codes, expect):
        """Load + measure; with scan_out dead (11/24, RT: the chain also mis-loads now and then) a load is verified
        by its current instead: |I - expect(V)| <= LOAD_TOL * expected dI (+ ZERO_TOL), else reload (2x), then bad."""
        for k in range(3):
            ld(label, codes); time.sleep(0.5)
            I, sI = i18(NPOINT)
            V = psu_state()['CH2']['v']
            e = expect(V)
            if e is None or abs(I - e[0]) <= LOAD_TOL * e[1] + ZERO_TOL:
                return I, sI, V
            log(f'  {label}: I = {I*1e6:.2f} uA, expected {e[0]*1e6:.2f} uA from the last point -> '
                + ('reload' if k < 2 else 'still off after 2 reloads: ignored'))
        bad[label] = f'current {I*1e6:.1f} uA vs expected {e[0]*1e6:.1f} uA after 2 reloads'
        return I, sI, V

    I0_ref = R_REF[2] if R_REF is not None else None
    I0a, s0a, _ = checked('zero_a', word('zero'), lambda V: None if I0_ref is None else (I0_ref, 0.0))
    rows, r_est = [], None
    for w in words:
        Gw = G(word(w))
        V = psu_state()['CH2']['v']
        if r_est is not None and I0a + V * Gw / r_est > I18_PLAN:
            log(f'  skip {w}: predicted {(I0a + V*Gw/r_est)*1e3:.2f} mA > {I18_PLAN*1e3} mA')
            rows.append((w, Gw, V, np.nan, np.nan)); continue
        I, sI, V = checked(w, word(w), lambda V: None if R_REF is None else
                           (I0a + V * Gw / (R_REF[0] + R_REF[1] * Gw), V * Gw / (R_REF[0] + R_REF[1] * Gw)))
        rows.append((w, Gw, V, I, sI))
        watchdog(w)
        if adaptive and I - I0a > 20e-6:
            r_est = V * Gw / (I - I0a)
        log(f'  {w:>12s}  G = {Gw:7.4f}  V18 = {V:.3f} V  I = {I*1e6:9.2f} +- {sI*1e6:.2f} uA  '
            f'dI = {(I-I0a)*1e6:9.2f} uA  R = {V*Gw/(I-I0a) if I-I0a > 0 else np.nan:10.1f} Ohm')
    I0b, s0b, _ = checked('zero_b', word('zero'), lambda V: (I0a, 0.0))
    byw = {w: I for w, Gw, V, I, _ in rows}
    if after in byw and np.isfinite(byw[after]):        # the word held until the next point: same current as above
        res['I_after'], _, _ = checked('after', word(after), lambda V: (byw[after], byw[after] - I0a))
    else:
        ld('after', word(after))
    res['bad'] = bad
    if res['unverified']:
        log(f'  scan_out readback dead (stuck high) on {res["unverified"]} loads: those loads kept, unverified')
    for k, why in bad.items():
        log(f'  IGNORED {k}: {why}')
    if 'zero_a' in bad:
        I0a, s0a = I0b, s0b
    if 'zero_b' in bad:
        I0b, s0b = I0a, s0a
    if 'zero_a' in bad and 'zero_b' in bad:
        I0a = I0b = np.nan
    rows = [(w, Gw, V, np.nan if w in bad else I, np.nan if w in bad else sI) for w, Gw, V, I, sI in rows]
    I0 = 0.5 * (I0a + I0b)
    ok = [(w, Gw, V, I) for w, Gw, V, I, _ in rows if np.isfinite(I)]
    x = np.array([V * Gw for _, Gw, V, _ in ok]); y = np.array([I - I0 for *_, I in ok])
    Rfit = float(np.sum(x * x) / np.sum(x * y)) if len(ok) else np.nan      # y = x / R
    R0 = Rs = np.nan
    if len({round(Gw, 6) for _, Gw, _, _ in ok}) > 1:
        Gs = np.array([Gw for _, Gw, _, _ in ok]); Ry = x / y
        Rs, R0 = np.polyfit(Gs, Ry, 1)
        log(f'  2-param fit V*G/dI = R0 + Rs*G: R0 = {R0:.1f} Ohm, Rs = {Rs:.2f} Ohm (series drop before the chip)')
    res.update(R0=R0, Rs=Rs, s0a=s0a, s0b=s0b)
    res.update(I0a=I0a, I0b=I0b, I0=I0, rows=rows, R=Rfit,
               R_each={w: V * Gw / (I - I0) for w, Gw, V, I in ok},
               resid=float(np.std(y - x / Rfit) / np.mean(np.abs(y))) if len(ok) > 1 else np.nan,
               V1=s['CH1']['v'])
    log(f'  zero before/after {I0a*1e6:.2f} / {I0b*1e6:.2f} uA | R_fit = {Rfit:.1f} Ohm | '
        f'rel. residual {res["resid"]*100:.2f} %')
    return res


V_SWEEP = (1.0, 1.2, 1.4, 1.6, 1.8)     # CH2 setpoints (V); 1.8 = the normal setpoint, never above


def point_iv():
    """No code loading (scan chain dead 11/20): VDD18 swept over V_SWEEP and back to 1.8 V; the ladders keep their
    power-up codes, so the VDD18 load is a fixed resistor network: R_eff = dV/dI (fit), I(1.8 V) at the setpoint."""
    s, _ = watchdog('point start')
    V, I, sI = [], [], []
    for v in V_SWEEP:
        psu.write(f':SOUR2:VOLT {v}'); time.sleep(1.2)
        i, si = i18(); V.append(psu_state()['CH2']['v']); I.append(i); sI.append(si)
        watchdog(f'VDD18 {v} V')
    psu.write(':SOUR2:VOLT 1.8'); time.sleep(0.5)
    V, I = np.array(V), np.array(I)
    a, b = np.polyfit(V, I, 1)                  # I = a V + b
    log('  ' + '  '.join(f'{v:.3f} V {i*1e6:.1f} uA' for v, i in zip(V, I)) +
        f' | R_eff = {1/a:.1f} Ohm, I-intercept {b*1e6:.2f} uA')
    return dict(t=time.time(), V=V, I=I, sI=np.array(sI), R_eff=1 / a, I_icpt=b, V1=s['CH1']['v'],
                I18=I[-1], V18=V[-1])


WORDS_QUICK = ['ch0:0x8000', 'all:0x8000', 'ch0:0x4000', 'all:0x4000', 'ch0:0xAAAA', 'all:0xC000', 'all:0xAAAA',
               'all:0x5554']


def quick():
    attach()
    point(WORDS_QUICK, adaptive=True)
    load(word('zero'))
    log('quick test done, all codes 0, supplies left on')


# ---------------------------------------------------------------- warmup
WORDS_WARM = ['all:0x8000', 'all:0x4000', 'all:0xC000', 'all:0xAAAA', 'all:0x5554']


def T04():
    from edes.modules.temperature_sensor.utils import query_temps
    for _ in range(5):
        try:
            r = query_temps(stages=('0.4K',), timeout_s=60)
            if '0.4K' in r:
                return float(r['0.4K'][0])
        except Exception as e:
            log('T read failed:', e)
        time.sleep(5)
    return np.nan


def wfit(r):
    """Error bars from the current noise. Per word: y = V*G/(I - I0), sigma_y from the standard errors of I and I0
    (single-reading std / sqrt(NPOINT)); weighted fit y = R0 + Rs*G; covariance scaled by the reduced chi^2 when
    the scatter between words exceeds the current noise (so drift / excess noise also widens the error bar)."""
    sI0 = 0.5 * np.hypot(r['s0a'], r['s0b']) / np.sqrt(NPOINT)
    G_, y, sy = [], [], []
    for w, Gw, V, I, sI in r['rows']:
        if np.isfinite(I):
            dI = I - r['I0']
            G_.append(Gw); y.append(V * Gw / dI); sy.append(V * Gw / dI * np.hypot(sI / np.sqrt(NPOINT), sI0) / dI)
    G_, y, sy = map(np.array, (G_, y, sy))
    if len(y) < 3 or not np.isfinite(r['I0']):
        return (np.nan,) * 5
    (Rs, R0), cov = np.polyfit(G_, y, 1, w=1 / sy, cov='unscaled')
    chi2 = float(np.sum(((y - (R0 + Rs * G_)) / sy) ** 2) / max(len(y) - 2, 1))
    cov = cov * max(1.0, chi2)
    return R0, np.sqrt(cov[1, 1]), Rs, np.sqrt(cov[0, 0]), chi2


def plot(csv, cont):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax, plot_ax_errbar
    big_plt_font()
    d = np.atleast_1d(np.genfromtxt(csv, delimiter=',', names=True))
    c = np.atleast_1d(np.genfromtxt(cont, delimiter=',', names=True))
    if len(c) and os.path.exists(BADF):
        b = np.atleast_1d(np.genfromtxt(BADF, delimiter=',', names=True, dtype=None, encoding=None))
        keep = np.ones(len(c), bool)
        for x in b:
            if x['what'] == 'hold':
                keep &= ~((c['unix'] >= x['unix_start']) & (c['unix'] <= x['unix_end']))
        c = c[keep]
    unv = np.zeros(len(d), bool)
    if os.path.exists(BADF):
        b = np.atleast_1d(np.genfromtxt(BADF, delimiter=',', names=True, dtype=None, encoding=None))
        for x in b:
            if x['what'] == 'unverified':
                unv |= np.isclose(d['T'], x['T'], atol=1e-3)
    fig, ax = plt.subplots(2, 1, figsize=(8, 8.5), sharex=True)
    plot_ax_errbar(ax[0], d['T'][~unv], d['R0'][~unv] / 1e3, d['sR0'][~unv] / 1e3, fmt='o', color='C0', capsize=3,
                   label=f'every 4 K: weighted fit over {len(WORDS_WARM)} code words, +-1 sigma '
                         '(mismatched scan_out loads dropped)', ylabel='unit-cell R (kOhm)')
    if unv.any():
        ax[0].errorbar(d['T'][unv], d['R0'][unv] / 1e3, d['sR0'][unv] / 1e3, fmt='o', mfc='none', color='C0',
                       capsize=3, label='scan_out stuck high: loads unverified')
    ax[0].legend(fontsize=8)
    if len(c):
        ax[1].plot(c['T'], c['sI18'] * 1e6, '.', ms=3, color='C0', label=f'{HOLD_WORD}: every poll')
    plot_ax(ax[1], d['T'], d['sI_hold'] * 1e6, 'o', color='C1', label=f'{HOLD_WORD}: at the 4 K points',
            xlabel='0.4K stage T (K)', ylabel='current noise: std of one reading (uA)')
    rel = np.nanmedian(d['sI_hold'] / d['I_hold']) if len(d) else np.nan
    ax[1].set_title(f'median {rel*100:.2f} % of I per reading; error of a {NPOINT}-reading mean '
                    f'= std / sqrt({NPOINT})', fontsize=10)
    fig.suptitle('Cryo-DAC 16-bit R-2R unit-cell R vs T (warmup 11/20)\n'
                 f'swept: T; fixed: VDD18 {np.nanmedian(d["V18"]):.3f} V (setpoint {V_HOLD} V), '
                 f'VDD09 {np.nanmedian(d["V1"]):.3f} V\nR = VDD18 * sum g(code) / (I - I(code 0)), series R fitted',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT + 'R_vs_T.png', dpi=130)
    plt.close(fig)


READBACK_DEAD = 120                    # flush readback ones >= this: scan_out stuck, readback unusable
BADF = OUT + 'rvt_R_scan_bad.csv'      # loads ignored because scan_out did not match scan_in
V_HOLD = 1.5
HOLD_WORD = 'all:0x4000'
WORDS_WARM = ['all:0x8000', 'all:0x4000', 'all:0xC000', 'all:0x5554', 'all:0xAAAA']


def warmup(step, t_end):
    """Every `step` K of the 0.4K stage: zero + WORDS_WARM with NPOINT readings each -> weighted fit (wfit) R0 +- sR0,
    Rs -> rvt_R_4K.csv; in between HOLD_WORD stays loaded and every poll (NPOLL readings) gives
    R = V*G/(I - I0) - Rs*G with the last point's I0, Rs -> rvt_R_cont.csv. VDD18 held at V_HOLD."""
    attach()
    csv, cont = OUT + 'rvt_R_4K.csv', OUT + 'rvt_R_cont.csv'
    ws = [w.replace(':', '_') for w in WORDS_WARM]
    if not os.path.exists(csv):
        open(csv, 'w').write('unix,T,V1,V18,I0,sI0,R0,sR0,Rs,sRs,chi2,I_hold,sI_hold,' +
                             ','.join(f'I_{w},sI_{w}' for w in ws) + '\n')
    if not os.path.exists(cont):
        open(cont, 'w').write('unix,T,V1,V18,I18,sI18,R,sR\n')
    if abs(float(q(':APPL? CH2').split(',')[1]) - V_HOLD) > 1e-3:
        raise SystemExit(f'CH2 setpoint is not {V_HOLD} V: power up with dp822_check.py {V_HOLD} first')
    Gh = G(word(HOLD_WORD))
    nxt, last_point, n, I0, Rs = -1.0, time.time(), 0, 0.0, 0.0
    prev = np.atleast_1d(np.genfromtxt(csv, delimiter=',', names=True))
    if prev.size and np.isfinite(prev['T']).any():        # restart: resume the 4 K schedule, reuse I0 / Rs
        nxt = step * (np.floor(np.nanmax(prev['T']) / step) + 1)
        I0, Rs = float(prev['I0'][-1]), float(prev['Rs'][-1])
        log(f'resuming: last point {np.nanmax(prev["T"]):.2f} K, next at {nxt:.0f} K')
    global LAST
    if not os.path.exists(BADF):
        open(BADF, 'w').write('unix_start,unix_end,T,what,reason\n')
    if prev.size and np.isfinite(prev['T']).any():        # the previous process left HOLD_WORD in the chain
        load_bits = [0] * 128
        for ch, c in enumerate(word(HOLD_WORD)):
            load_bits[ch*16:ch*16+16] = [(c >> k) & 1 for k in range(16)]
        LAST = np.array(load_bits)
    hold_start = time.time()
    announce('DAC R versus T logger started')
    while True:
        T = T04()
        if np.isfinite(T) and (T >= nxt or (T > t_end - 15 and time.time() - last_point > 3600)):
            stalled = T < nxt
            log(f'--- point at 0.4K stage {T:.2f} K')
            r = point(WORDS_WARM, adaptive=True, after=HOLD_WORD)
            with open(BADF, 'a') as fb:
                if r.get('prev_err'):
                    fb.write(f'{hold_start:.1f},{r["t"]:.1f},{T:.4f},hold,{r["prev_err"]}/128 scan_out bits differ\n')
                    log(f'  IGNORED the {HOLD_WORD} polls since the last point: {r["prev_err"]}/128 scan_out bits differ')
                for k, why in r['bad'].items():
                    if k != 'after':
                        fb.write(f'{r["t"]:.1f},{time.time():.1f},{T:.4f},{k},{why}\n')
                if r['unverified']:
                    fb.write(f'{r["t"]:.1f},{time.time():.1f},{T:.4f},unverified,scan_out stuck on {r["unverified"]} loads\n')
            hold_start = time.time()
            R0, sR0, Rs_new, sRs, chi2 = wfit(r)
            if np.isfinite(r['I0']):
                I0 = r['I0']
            if np.isfinite(R0):
                Rs = Rs_new
            else:
                log('  point unusable (fewer than 3 good words or both zeros bad): Rs/I0 kept from the last point')
            byw = {w: (I, sI) for w, Gw, V, I, sI in r['rows']}
            V18 = np.nanmean([V for w, Gw, V, I, _ in r['rows']])
            sI0 = 0.5 * np.hypot(r['s0a'], r['s0b'])
            row = [r['t'], T, r['V1'], V18, I0, sI0, R0, sR0, Rs, sRs, chi2, *byw[HOLD_WORD]]
            for w in WORDS_WARM:
                row += list(byw.get(w, (np.nan, np.nan)))
            open(csv, 'a').write(','.join(f'{x:.9g}' for x in row) + '\n')
            log(f'    weighted fit: R0 = {R0:.1f} +- {sR0:.1f} Ohm ({sR0/R0*1e6:.0f} ppm), Rs = {Rs:.2f} +- {sRs:.2f} Ohm, '
                f'reduced chi2 {chi2:.2f}; {HOLD_WORD} noise {byw[HOLD_WORD][1]*1e6:.2f} uA per reading')
            nxt = step * (np.floor(T / step) + 1)
            last_point = time.time()
            try:
                plot(csv, cont)
            except Exception as e:
                log('plot failed:', e)
            if T >= t_end or stalled:
                announce(f'DAC R versus T finished at {T:.0f} kelvin, R {R0/1e3:.2f} kilo ohm')
                log('done at', T, 'K;', HOLD_WORD, 'loaded, supplies left on')
                return
        s, _ = watchdog('poll')
        I, sI = i18(NPOLL)
        V = s['CH2']['v']
        dI = I - I0
        R = V * Gh / dI - Rs * Gh
        sR = V * Gh / dI * (sI / np.sqrt(NPOLL)) / dI
        open(cont, 'a').write(f'{time.time():.1f},{T:.4f},{s["CH1"]["v"]:.4f},{V:.4f},{I:.9g},{sI:.3g},{R:.6g},{sR:.3g}\n')
        n += 1
        if n % 10 == 0:
            try:
                plot(csv, cont)
            except Exception as e:
                log('plot failed:', e)
        time.sleep(10)


# ---------------------------------------------------------------- cooldown (2026-11-24)
OUT_COOL = '/home/electron/data/DAC_11242026/rvt_cool/'
REF_CSV = OUT + 'REFERENCE_rvt_R_4K_warmup_20261121.csv'      # warmup 11/20-21 (read-only reference)


def set_ref(R0, Rs, I0):
    global R_REF
    R_REF = (R0, Rs, I0)


def calibrate_sign():
    """Keithley lead orientation from the current step zero -> HOLD_WORD (leaves HOLD_WORD loaded)."""
    global SIGN
    raw = lambda: np.mean([dmm_read() for _ in range(NPOINT)])
    load(word('zero')); time.sleep(0.5); a = raw()
    load(word(HOLD_WORD)); time.sleep(0.5); b = raw()
    if abs(b - a) < 100e-6:
        all_off(f'no current step zero -> {HOLD_WORD} ({(b-a)*1e6:.1f} uA): codes not loading')
    SIGN = 1 if b > a else -1
    log(f'Keithley sign {SIGN:+d}: raw zero {a*1e6:.2f} uA, {HOLD_WORD} {b*1e6:.2f} uA')


def plot_cool(csv, cont, out):
    """Cooldown R(T) vs the warmup reference, in the user's plot style (global-preferences.md, 11/24): big_plt_font,
    C0/C1, edes plot helpers, short Title-Case title / labels / legends, (a)/(b) as panel titles, concise
    journal-style caption below the figure (bold lead, no figure number)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax, plot_ax_errbar, title_case_figure
    from edes.experiments.analysis.rfsoc_spectrum import fig_caption
    big_plt_font()
    d = np.atleast_1d(np.genfromtxt(csv, delimiter=',', names=True))
    c = np.atleast_1d(np.genfromtxt(cont, delimiter=',', names=True))
    ref = np.atleast_1d(np.genfromtxt(REF_CSV, delimiter=',', names=True))
    ref = ref[np.argsort(ref['T'])]
    if len(c) and os.path.exists(BADF):           # hold polls on a mis-loaded word (BADF 'hold' spans)
        b = np.atleast_1d(np.genfromtxt(BADF, delimiter=',', names=True, dtype=None, encoding=None))
        keep = np.ones(len(c), bool)
        for x in b:
            if x['what'] == 'hold':
                keep &= ~((c['unix'] >= x['unix_start']) & (c['unix'] <= x['unix_end']))
        c = c[keep]
    d = d[np.isfinite(d['R0'])]
    unv = d['n_unv'] > 0
    fig, ax = plt.subplots(2, 1, figsize=(8, 9), sharex=True, layout='constrained')
    plot_ax_errbar(ax[0], ref['T'], ref['R0'] / 1e3, ref['sR0'] / 1e3, fmt='o', color='C1', capsize=3, label='Warmup')
    # hold polls (rvt_R_cont.csv) are only the load check between points: not plotted (user 11/25)
    mixed = unv.any() and (~unv).any()     # open markers only to tell unverified points from verified ones
    if (~unv).any() or not mixed:
        sel = ~unv if mixed else np.ones(len(d), bool)
        plot_ax_errbar(ax[0], d['T'][sel], d['R0'][sel] / 1e3, d['sR0'][sel] / 1e3, fmt='o', color='C0',
                       capsize=3, label='Cooldown')
    if mixed:
        plot_ax_errbar(ax[0], d['T'][unv], d['R0'][unv] / 1e3, d['sR0'][unv] / 1e3, fmt='o', mfc='none',
                       color='C0', capsize=3, label='Unverified')
    ax[0].set_title('(a) Cooldown vs Warmup', loc='left')
    ax[0].set_ylabel('Unit-Cell R (k$\\Omega$)')
    ax[0].legend(fontsize=11)
    inr = (d['T'] >= ref['T'].min()) & (d['T'] <= ref['T'].max())
    dR = np.where(inr, d['R0'] - np.interp(d['T'], ref['T'], ref['R0']), np.nan)
    sdR = np.hypot(d['sR0'], np.interp(d['T'], ref['T'], ref['sR0']))
    plot_ax_errbar(ax[1], d['T'], dR, sdR, fmt='o', color='C0', capsize=3,
                   xlabel='0.4K Stage T (K)', ylabel='$\\Delta R$ ($\\Omega$)')
    ax[1].axhline(0, color='k', lw=0.8)
    ax[1].set_title('(b) Cooldown minus Warmup', loc='left')
    fig.suptitle('DAC Unit-Cell R vs T')
    title_case_figure(fig)
    parts = [f'(a) {len(WORDS_WARM)}-word fits (\u00b11\u03c3) vs the 0.4K stage T at VDD18 {np.nanmedian(d["V18"]):.2f} V, '
             f'VDD09 {np.nanmedian(d["V1"]):.2f} V' + ('; open: scan_out dead, loads checked by current' if mixed else
                 '; scan_out was stuck high for every point, so each load was verified by its current' if unv.all() and len(d) else ''),
             '(b) Difference to the interpolated warmup']
    lead = 'Cryo-DAC unit-cell R on cooling'
    if len(d):
        i0, il = int(np.argmin(d['R0'])), int(np.argmin(d['T']))
        if d['T'][il] < d['T'][i0] - 10:
            lead = (f'R is lowest ({d["R0"][i0]:.0f} \u03a9) at {d["T"][i0]:.0f} K and rises '
                    f'{(d["R0"][il] / d["R0"][i0] - 1) * 100:.1f} % to {d["T"][il]:.0f} K')
    fig_caption(fig, 1, lead, parts, fontsize=12, max_lines=3)
    fig.savefig(out + 'R_vs_T_cool.png', dpi=130)
    plt.close(fig)


def cooldown(step, t_end, out=OUT_COOL):
    """warmup() reversed: a point at the start, then every `step` K going DOWN (T <= next multiple of step below);
    ends at T <= t_end, or after 2 h without a new point below t_end + 15 K (base reached). Same point / hold-poll
    scheme, own folder `out`; scan_out stuck high or low -> loads kept as unverified (counted per point:
    n_unv, n_hi, n_lo), so the T where the readback recovers is recorded. Keithley sign measured at the start."""
    global BADF, LAST
    os.makedirs(out, exist_ok=True)
    BADF = out + 'rvt_R_scan_bad.csv'
    attach()
    if abs(float(q(':APPL? CH2').split(',')[1]) - V_HOLD) > 1e-3:
        raise SystemExit(f'CH2 setpoint is not {V_HOLD} V: power up with dp822_check.py {V_HOLD} first')
    watchdog('cooldown start')
    calibrate_sign()                                     # leaves HOLD_WORD loaded
    csv, cont = out + 'rvt_R_4K.csv', out + 'rvt_R_cont.csv'
    ws = [w.replace(':', '_') for w in WORDS_WARM]
    if not os.path.exists(csv):
        open(csv, 'w').write('unix,T,V1,V18,I0,sI0,R0,sR0,Rs,sRs,chi2,I_hold,sI_hold,' +
                             ','.join(f'I_{w},sI_{w}' for w in ws) + ',n_unv,n_hi,n_lo\n')
    if not os.path.exists(cont):
        open(cont, 'w').write('unix,T,V1,V18,I18,sI18,R,sR\n')
    if not os.path.exists(BADF):
        open(BADF, 'w').write('unix_start,unix_end,T,what,reason\n')
    Gh = G(word(HOLD_WORD))
    nxt, last_point, n, I0, Rs = np.inf, time.time(), 0, 0.0, 0.0
    prev = np.atleast_1d(np.genfromtxt(csv, delimiter=',', names=True))
    if prev.size and np.isfinite(prev['T']).any():        # restart: resume the schedule, reuse I0 / Rs
        nxt = step * (np.ceil(np.nanmin(prev['T']) / step) - 1)
        I0, Rs = float(prev['I0'][-1]), float(prev['Rs'][-1])
        good = np.isfinite(prev['R0'])
        if good.any():
            set_ref(float(prev['R0'][good][-1]), float(prev['Rs'][good][-1]), I0)
        log(f'resuming: last point {np.nanmin(prev["T"]):.2f} K, next at {nxt:.0f} K')
    hold_start = time.time()
    announce('DAC R versus T cooldown logger started')
    while True:
        T = T04()
        if np.isfinite(T) and (T <= nxt or (T < t_end + 15 and time.time() - last_point > 7200)):
            stalled = T > nxt
            log(f'--- point at 0.4K stage {T:.2f} K')
            r = point(WORDS_WARM, adaptive=True, after=HOLD_WORD)
            with open(BADF, 'a') as fb:
                if r.get('prev_err'):
                    fb.write(f'{hold_start:.1f},{r["t"]:.1f},{T:.4f},hold,{r["prev_err"]}/128 scan_out bits differ\n')
                    log(f'  IGNORED the {HOLD_WORD} polls since the last point: {r["prev_err"]}/128 scan_out bits differ')
                for k, why in r['bad'].items():
                    if k != 'after':
                        fb.write(f'{r["t"]:.1f},{time.time():.1f},{T:.4f},{k},{why}\n')
                if r['unverified']:
                    fb.write(f'{r["t"]:.1f},{time.time():.1f},{T:.4f},unverified,'
                             f'scan_out stuck high {r["n_hi"]} / low {r["n_lo"]} loads\n')
            hold_start = time.time()
            R0, sR0, Rs_new, sRs, chi2 = wfit(r)
            if np.isfinite(r['I0']):
                I0 = r['I0']
            if np.isfinite(R0):
                Rs = Rs_new
                if 0.9 < R0 / (R_REF[0] if R_REF else R0) < 1.1:     # a wild fit must not become the reference
                    set_ref(R0, Rs, I0)
            else:
                log('  point unusable (fewer than 3 good words or both zeros bad): Rs/I0 kept from the last point')
            byw = {w: (I, sI) for w, Gw, V, I, sI in r['rows']}
            V18 = np.nanmean([V for w, Gw, V, I, _ in r['rows']])
            sI0 = 0.5 * np.hypot(r['s0a'], r['s0b'])
            row = [r['t'], T, r['V1'], V18, I0, sI0, R0, sR0, Rs, sRs, chi2, *byw[HOLD_WORD]]
            for w in WORDS_WARM:
                row += list(byw.get(w, (np.nan, np.nan)))
            row += [r['unverified'], r['n_hi'], r['n_lo']]
            open(csv, 'a').write(','.join(f'{x:.9g}' for x in row) + '\n')
            log(f'    weighted fit: R0 = {R0:.1f} +- {sR0:.1f} Ohm ({sR0/R0*1e6:.0f} ppm), Rs = {Rs:.2f} +- {sRs:.2f} Ohm, '
                f'reduced chi2 {chi2:.2f}; scan_out ' +
                (f'stuck (high {r["n_hi"]}, low {r["n_lo"]} of the loads)' if r['unverified'] else 'verified'))
            nxt = step * (np.ceil(T / step) - 1)
            last_point = time.time()
            try:
                plot_cool(csv, cont, out)
            except Exception as e:
                log('plot failed:', e)
            if T <= t_end or stalled:
                announce(f'DAC R versus T cooldown finished at {T:.1f} kelvin, R {R0/1e3:.2f} kilo ohm')
                log('done at', T, 'K;', HOLD_WORD, 'loaded, supplies left on')
                return
        s, _ = watchdog('poll')
        I, sI = i18(NPOLL)
        V = s['CH2']['v']
        if R_REF is not None:            # hold word still the right one? (current check, scan_out is dead)
            e = V * Gh / (R_REF[0] + R_REF[1] * Gh)
            for k in range(3):
                if abs(I - I0 - e) <= LOAD_TOL * e + ZERO_TOL:
                    break
                log(f'  hold poll: I = {I*1e6:.2f} uA, expected {(I0+e)*1e6:.2f} uA -> '
                    + (f'reload {HOLD_WORD}' if k < 2 else 'still off: poll not logged'))
                if k < 2:
                    load(word(HOLD_WORD)); time.sleep(0.5)
                    I, sI = i18(NPOLL)
            else:
                time.sleep(10); continue
        dI = I - I0
        R = V * Gh / dI - Rs * Gh
        sR = V * Gh / dI * (sI / np.sqrt(NPOLL)) / dI
        open(cont, 'a').write(f'{time.time():.1f},{T:.4f},{s["CH1"]["v"]:.4f},{V:.4f},{I:.9g},{sI:.3g},{R:.6g},{sR:.3g}\n')
        n += 1
        if n % 10 == 0:
            try:
                plot_cool(csv, cont, out)
            except Exception as e:
                log('plot failed:', e)
        time.sleep(10)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('quick', 'warmup', 'cooldown'))
    ap.add_argument('--step', type=float, default=4.0)
    ap.add_argument('--t-end', type=float, default=None, help='default 288 K (warmup) / 4 K (cooldown)')
    a = ap.parse_args()
    if a.t_end is None:
        a.t_end = 4.0 if a.mode == 'cooldown' else 288.0
    out = OUT_COOL if a.mode == 'cooldown' else OUT
    os.makedirs(out, exist_ok=True)
    LOG = open(out + f'rvt_{a.mode}.log', 'a')
    dmm.write(':CONF:CURR:DC 0.01'); dmm.write(':CURR:DC:NPLC 1'); dmm.write(':SAMP:COUN 1')
    dmm.write(':TRIG:COUN 1'); dmm.write(':TRIG:SOUR IMM')
    dmm.query('*OPC?')
    try:
        if a.mode == 'quick':
            quick()
        elif a.mode == 'warmup':
            warmup(a.step, a.t_end)
        else:
            cooldown(a.step, a.t_end)
    except SystemExit:
        raise
    except Exception as e:
        import traceback; traceback.print_exc(file=LOG)
        all_off(f'{type(e).__name__}: {e}'[:120])


if __name__ == '__main__':
    main()
