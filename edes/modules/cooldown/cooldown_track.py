"""Cooldown tracker: helical-resonator S11 (SSA3032X-R VNA mode, current screen settings) + pMOS IV vs temperature.

    python cooldown_track.py [--out /home/electron/data/cooldown_MMDDYYYY] [--no-iv] [--dT 2] [--poll 60]
    stop:  touch <out>/STOP   (finishes a running IV sweep first, then exits)
    view:  watch -t -n 2 cat <out>/status.txt   (launched in a gnome-terminal by start_cooldown_track.sh)

Every --poll s: Bluefors temperatures (40K, 4K, 0.4K flanges, http://192.168.169.102:5001) -> temps.csv. A new
data point is taken when the 0.4K-stage T moved by >= step = min(--dT, --dT-rel * T) since the last one (2 K above
20 K, 10 % below), or --max-gap s passed (heartbeat, e.g. at base). Each S11 point: one
sweep (single trigger, LOG MAG + PHASE of the same sweep, display restored to LOG MAG / continuous), complex fit
(s11_fit.fit_s11) -> fr, Ql, Qc, Qi. Raw trace -> s11/s11_<time>.npz, summary row -> s11_summary.csv.

IV (pMOS, t28_IV/pmos_iv.py, own power sequencing and safety): starts only when no other pmos_iv.py is running, then
re-runs with the same temperature step rule (step from the start T of the last run). On restart the last T of
each is read back from s11_summary.csv / iv_runs.csv.
Grid: fine-preset V_SG (34 values) x --iv-vsd values; drain servo compensates the IR drop up to the safe limits
(drain <= V_S0, every node <= 0.9 V); soft cap --iv-icap ends a sweep early, hard abort --iv-iabort.
Two consecutive IV failures disable IV tracking (S11 continues).
"""
import argparse, csv, glob, os, re, signal, subprocess, sys, time, traceback
from datetime import datetime
import numpy as np
import pyvisa as visa

from edes.modules.temperature_sensor.utils import query_temps
from edes.modules.cooldown.s11_fit import fit_s11

PY = '/home/electron/miniconda3/envs/e/bin/python'
IV_DIR = '/home/electron/edes/edes/modules/transistors/t28_IV'
SSA_ADDR = 'TCPIP::192.168.169.161::INSTR'
STAGES = ('40K', '4K', '0.4K')


def announce(text, fail=False):
    try:
        subprocess.run([os.path.expanduser('~/.claude/announce.sh')] + (['--fail'] if fail else []) + [text], timeout=60)
    except Exception:
        pass


class SSA:
    def __init__(self):
        self.s = visa.ResourceManager().open_resource(SSA_ADDR); self.s.timeout = 60000

    def settings(self):
        q = lambda c: self.s.query(c).strip()
        return dict(mode=q(':INSTrument:SELect?'), start=float(q(':SENSe:FREQuency:STARt?')),
                    stop=float(q(':SENSe:FREQuency:STOP?')), points=int(float(q(':SENSe:SWEep:POINts?'))),
                    ifbw=float(q(':SENSe:BWIDth?')), power=float(q(':SOURce:POWer?')),
                    param=q(':CALCulate1:PARameter1:DEFine?'))

    def fdata(self):
        return np.array(self.s.query(':CALCulate1:DATA:FDATa?').strip().split(','), float)

    def s11(self):
        st = self.settings()
        if st['mode'] != 'VNA':
            raise RuntimeError(f"SSA not in VNA mode ({st['mode']})")
        try:
            self.s.write(':INITiate:CONTinuous OFF'); self.s.write(':INITiate:IMMediate'); self.s.query('*OPC?')
            self.s.write(':CALCulate1:FORMat MLOGarithmic'); a = self.fdata()
            self.s.write(':CALCulate1:FORMat PHASe'); b = self.fdata()
        finally:
            self.s.write(':CALCulate1:FORMat MLOGarithmic'); self.s.write(':INITiate:CONTinuous ON')
        f, mag, ph = a[0::2], a[1::2], b[1::2]           # PHASe FDATa returns (phase, phase) pairs
        return f, mag, ph, st


def other_iv_running(own=None):
    out = subprocess.run(['pgrep', '-f', f'{PY} pmos_iv.py'], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if own is None or int(p) != own]


def last_tqdm(path):
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, 2); n = fh.tell(); fh.seek(max(0, n - 4000))
            txt = fh.read().decode(errors='ignore')
        parts = [p.strip() for p in re.split(r'[\r\n]', txt) if p.strip()]
        bars = [p for p in parts if '|' in p and 'pt' in p]
        return bars[-1] if bars else (parts[-1] if parts else '')
    except Exception:
        return ''


def fmt_T(T):
    return '  '.join(f"{s} {T[s]:7.2f} K" if np.isfinite(T.get(s, np.nan)) else f"{s}   --   " for s in STAGES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f"/home/electron/data/cooldown_{datetime.now():%m%d%Y}")
    ap.add_argument('--poll', type=float, default=60.0, help='temperature poll period (s)')
    ap.add_argument('--dT', type=float, default=2.0, help='new point every dT (K) of the 0.4K stage')
    ap.add_argument('--dT-rel', type=float, default=0.10, help='... or every dT_rel*T if smaller (low T)')
    ap.add_argument('--max-gap', type=float, default=1800.0, help='S11 heartbeat (s)')
    ap.add_argument('--no-iv', action='store_true')
    ap.add_argument('--iv-device', default='M8'); ap.add_argument('--iv-W', default='32u'); ap.add_argument('--iv-L', default='30n')
    ap.add_argument('--iv-vsd', type=float, nargs='+', default=[0.35, 0.60])
    ap.add_argument('--iv-iabort', type=float, default=0.030)
    ap.add_argument('--iv-icap', type=float, default=0.025)
    ap.add_argument('--iv-max-gap', type=float, default=1800.0)
    ap.add_argument('--iv-swap-meters', action='store_true')
    ap.add_argument('--once', action='store_true', help='one S11 point, then exit (test)')
    args = ap.parse_args()
    out = args.out
    for d in (out, f'{out}/s11', f'{out}/iv'):
        os.makedirs(d, exist_ok=True)
    s11csv, ivcsv, logf = f'{out}/s11_summary.csv', f'{out}/iv_runs.csv', f'{out}/tracker.log'
    tcsv = f'{out}/temps.csv'
    stopf, statusf = f'{out}/STOP', f'{out}/status.txt'
    if os.path.exists(stopf):
        os.remove(stopf)

    def log(m):
        line = f'{datetime.now():%Y-%m-%d %H:%M:%S} {m}'
        print(line, flush=True)
        with open(logf, 'a') as fh:
            fh.write(line + '\n')

    s11_cols = ['time', 'unix'] + [f'T_{s}' for s in STAGES] + ['fr', 'fr_err', 'Ql', 'Ql_err', 'Qc', 'Qc_err',
               'Qi', 'Qi_err', 'theta', 'tau', 'rel_rms', 'dip_dB', 'file']
    iv_cols = ['start', 'end', 'unix_start', 'unix_end'] + [f'T_{s}_start' for s in STAGES] + \
              [f'T_{s}_end' for s in STAGES] + ['exit_code', 'file', 'console']
    for p, cols in ((s11csv, s11_cols), (ivcsv, iv_cols), (tcsv, ['time', 'unix'] + [f'T_{s}' for s in STAGES])):
        if not os.path.exists(p):
            with open(p, 'w', newline='') as fh:
                csv.writer(fh).writerow(cols)

    ssa = SSA()
    log(f'start: out {out}; SSA {ssa.settings()}; IV ' + ('off' if args.no_iv else
        f'{args.iv_device} V_SD {args.iv_vsd} V, soft cap {args.iv_icap*1e3:.0f} mA, abort {args.iv_iabort*1e3:.0f} mA'))
    T = {s: np.nan for s in STAGES}
    last = {}                                  # last S11 fit
    iv = dict(proc=None, console=None, t0=None, T0=None, T_last=None, t_last=None, fails=0,
              enabled=not args.no_iv, n=0, summary='', state='waiting')
    s11st = dict(T_last=None, t_last=None)

    def step(Tr):
        return min(args.dT, args.dT_rel * Tr)

    def moved(Tn, Tr):
        return Tr is None or not np.isfinite(Tn) or abs(Tn - Tr) >= step(Tr)
    # resume: last S11 / IV temperatures from the csv files
    for p, key, st in ((s11csv, 'T_0.4K', s11st), (ivcsv, 'T_0.4K_start', iv)):
        try:
            rows = list(csv.DictReader(open(p)))
            if rows:
                st['T_last'] = float(rows[-1][key])
                st['t_last'] = float(rows[-1]['unix' if p == s11csv else 'unix_start'])
        except Exception as e:
            log(f'resume from {p} failed: {e}')
    log(f"temperature step: min({args.dT} K, {args.dT_rel*100:.0f}% of T) on the 0.4K stage; resume S11 at "
        f"{s11st['T_last']} K, IV at {iv['T_last']} K")
    edge_warned = False
    n_s11 = 0
    t_start = time.time()
    stop = False

    def on_term(sig, frm):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, on_term)

    while True:
        t_loop = time.time()
        # ---- temperatures
        try:
            r = query_temps(STAGES, timeout_s=45)
            for s in STAGES:
                if s in r:
                    T[s] = float(r[s][0])
        except Exception as e:
            log(f'temperature query failed: {e}')
        with open(tcsv, 'a', newline='') as fh:
            csv.writer(fh).writerow([datetime.now().isoformat(timespec='seconds'), f'{time.time():.1f}'] +
                                    [f'{T[s]:.4f}' for s in STAGES])
        # ---- S11 (when the 0.4K stage moved by one step, or heartbeat)
        do_s11 = args.once or moved(T['0.4K'], s11st['T_last']) or time.time() - s11st['t_last'] >= args.max_gap
        try:
            if not do_s11:
                raise StopIteration
            f, mag, ph, st = ssa.s11()
            z = 10 ** (mag / 20) * np.exp(1j * np.deg2rad(ph))
            fit = fit_s11(f, z)
            now = datetime.now()
            fn = f"{out}/s11/s11_{now:%Y%m%d_%H%M%S}.npz"
            np.savez(fn, f=f, mag_dB=mag, phase_deg=ph, unix=time.time(), settings=str(st),
                     **{f'T_{s}': T[s] for s in STAGES}, fit_p=fit['p'])
            row = [now.isoformat(timespec='seconds'), f'{time.time():.1f}'] + [f'{T[s]:.4f}' for s in STAGES] + \
                  [f"{fit[k]:.6g}" for k in ('fr', 'fr_err', 'Ql', 'Ql_err', 'Qc', 'Qc_err', 'Qi', 'Qi_err',
                                            'theta', 'tau', 'rel_rms')] + [f'{mag.min():.3f}', os.path.basename(fn)]
            with open(s11csv, 'a', newline='') as fh:
                csv.writer(fh).writerow(row)
            last = dict(fit, dip=mag.min(), time=now, T=T['0.4K'])
            n_s11 += 1
            s11st['T_last'], s11st['t_last'] = T['0.4K'], time.time()
            span = f[-1] - f[0]
            if not edge_warned and (fit['fr'] - f[0] < 0.1 * span or f[-1] - fit['fr'] < 0.1 * span):
                edge_warned = True
                log(f"WARNING resonance {fit['fr']/1e6:.3f} MHz near the edge of the SSA span "
                    f"{f[0]/1e6:.2f}-{f[-1]/1e6:.2f} MHz - re-center the span")
                announce('cooldown tracker, resonance near the edge of the span', fail=True)
            if fit['rel_rms'] > 0.05:
                log(f"note: S11 fit residual {fit['rel_rms']:.3f} (poor fit)")
        except StopIteration:
            pass
        except Exception as e:
            log(f'S11 failed: {e}')
        if args.once:
            log(f"once: fr {last.get('fr', np.nan)/1e6:.4f} MHz Ql {last.get('Ql', np.nan):.1f} "
                f"Qc {last.get('Qc', np.nan):.1f} Qi {last.get('Qi', np.nan):.1f}; T {fmt_T(T)}")
            return
        # ---- IV
        T4 = T['0.4K']
        if iv['proc'] is not None and iv['proc'].poll() is not None:
            code = iv['proc'].returncode
            files = sorted(glob.glob(f"{out}/iv/RT_{args.iv_device}_*.npz"), key=os.path.getmtime)
            fnz = files[-1] if files and os.path.getmtime(files[-1]) >= iv['t0'] else ''
            with open(ivcsv, 'a', newline='') as fh:
                csv.writer(fh).writerow([datetime.fromtimestamp(iv['t0']).isoformat(timespec='seconds'),
                                         datetime.now().isoformat(timespec='seconds'), f"{iv['t0']:.1f}",
                                         f'{time.time():.1f}'] + [f"{iv['T0'][s]:.4f}" for s in STAGES] +
                                        [f'{T[s]:.4f}' for s in STAGES] + [code, os.path.basename(fnz),
                                                                           os.path.basename(iv['console'])])
            if code == 0:
                iv['fails'] = 0; iv['n'] += 1
                try:
                    d = np.load(fnz); Im = np.abs(d['I'].mean(-1))
                    iv['summary'] = (f"run {iv['n']} at 0.4K {iv['T0']['0.4K']:.1f} K: max |I_D| " +
                                     ', '.join(f"{v:.2f} V: {np.nanmax(Im[:, k])*1e3:.2f} mA"
                                               for k, v in enumerate(d['VDS'])) + f", V_S0 {float(d['VS0']):.4f} V")
                except Exception as e:
                    iv['summary'] = f"run {iv['n']} done ({e})"
                log(f"IV {iv['summary']}")
            else:
                iv['fails'] += 1
                log(f"IV run failed (exit {code}), see {iv['console']}")
                if iv['fails'] >= 2:
                    iv['enabled'] = False
                    log('IV tracking disabled after 2 consecutive failures (S11 continues)')
                    announce('cooldown tracker, IV tracking stopped after two failures', fail=True)
            iv['proc'] = None
            iv['T_last'], iv['t_last'] = iv['T0']['0.4K'], iv['t0']
        if iv['proc'] is None and iv['enabled'] and not stop and not os.path.exists(stopf):
            busy = other_iv_running()
            if busy:
                iv['state'] = f'waiting: another pmos_iv.py run in progress (pid {busy[0]})'
            else:
                due = moved(T4, iv['T_last']) or time.time() - iv['t_last'] >= args.iv_max_gap
                if iv['fails'] and time.time() - iv['t_last'] < 600:
                    due = False                        # retry a failed run after 10 min
                if due:
                    iv['console'] = f"{out}/iv/console_{datetime.now():%Y%m%d_%H%M%S}.txt"
                    cmd = [PY, 'pmos_iv.py', '--device', args.iv_device, '--W', args.iv_W, '--L', args.iv_L,
                           '--polarity', 'pmos', '--preset', 'fine', '--vds'] + [f'{v:g}' for v in args.iv_vsd] + \
                          ['--iabort', f'{args.iv_iabort:g}', '--icap', f'{args.iv_icap:g}', '--quiet',
                           '--out', f'{out}/iv'] + (['--swap-meters'] if args.iv_swap_meters else [])
                    iv['proc'] = subprocess.Popen(cmd, cwd=IV_DIR, stdout=open(iv['console'], 'w'),
                                                  stderr=subprocess.STDOUT, start_new_session=True)
                    iv['t0'], iv['T0'] = time.time(), dict(T)
                    log(f"IV run started at 0.4K {T4:.2f} K: {' '.join(cmd[1:])}")
                else:
                    iv['state'] = (f"next IV when 0.4K T moves {step(iv['T_last']):.2f} K from {iv['T_last']:.2f} K "
                                   f"or in {max(0, args.iv_max_gap - (time.time() - iv['t_last']))/60:.0f} min")
        if iv['proc'] is not None:
            iv['state'] = 'running: ' + last_tqdm(iv['console'])
        elif not iv['enabled']:
            iv['state'] = 'off' if args.no_iv else 'disabled (failures)'
        # ---- status
        el = time.time() - t_start
        lines = [f"COOLDOWN TRACKER   {datetime.now():%Y-%m-%d %H:%M:%S}   running {el/3600:.2f} h   out {out}",
                 '', f'Temperatures: {fmt_T(T)}', '']
        if last:
            lines += [f"S11 #{n_s11} ({last['time']:%H:%M:%S}, 0.4K {last['T']:.2f} K; next at "
                      f"+-{step(s11st['T_last']):.2f} K):  fr {last['fr']/1e6:.4f} MHz   dip {last['dip']:.2f} dB",
                      f"   Ql {last['Ql']:9.1f} +- {last['Ql_err']:.1f}",
                      f"   Qc {last['Qc']:9.1f} +- {last['Qc_err']:.1f}",
                      f"   Qi {last['Qi']:9.1f} +- {last['Qi_err']:.1f}     (fit residual {last['rel_rms']:.4f})"]
        else:
            lines += ['S11: no data yet']
        lines += ['', f"IV ({args.iv_device}, V_SD {args.iv_vsd} V): {iv['state']}"]
        if iv['summary']:
            lines += [f"   last: {iv['summary']}"]
        lines += ['', f'stop: touch {stopf}']
        with open(statusf, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        if stop or os.path.exists(stopf):
            if iv['proc'] is not None:
                log('stop requested: waiting for the running IV sweep to finish')
                iv['proc'].wait()
                continue
            log('stopped')
            with open(statusf, 'a') as fh:
                fh.write('\nSTOPPED\n')
            return
        time.sleep(max(1.0, args.poll - (time.time() - t_loop)))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        announce('cooldown tracker aborted, see tracker log', fail=True)
        raise
