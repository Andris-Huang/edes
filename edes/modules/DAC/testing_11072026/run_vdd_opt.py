"""11/08 job: find the best VDD18 for INL/DNL at 4 K, then noise + Allan deviation there.
    python run_vdd_opt.py [--skip-sweep]

1. inl_vdd_sweep.py --vdd 0.90 0.92 ... 1.30 (20 mV steps; 1.00 / 1.20 V reused from the 11/07 sweep), full
   INL/DNL scan per point (~15 min each), supplies off at the end.
2. vdd_opt_plot.py: worst-case INL / DNL vs VDD18 (all points 0.8 - 1.8 V), best VDD18 in 0.90 - 1.30 V.
3. allan_fs.py --vdd18 <best>: 5 min of reads at full scale + 1 min at code 0, Allan deviation; supplies off.
Any failing step stops the job (each step powers down by itself and announces with --fail).
Log: /home/electron/data/DAC_11072026/vdd_opt.log (this script's own progress lines start with '###').
"""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ROOT = '/home/electron/data/DAC_11072026/'
EXISTING = (1.00, 1.20)


def step(name, args):
    print(f'### {time.strftime("%H:%M:%S")} START {name}', flush=True)
    r = subprocess.run([PY, '-u'] + args, cwd=HERE, env={**os.environ, 'MPLBACKEND': 'Agg'})
    print(f'### {time.strftime("%H:%M:%S")} {"DONE" if r.returncode == 0 else "FAILED"} {name} (exit {r.returncode})', flush=True)
    if r.returncode != 0:
        subprocess.run([os.path.expanduser('~/.claude/announce.sh'), '--fail', f'VDD optimisation aborted in {name}'])
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-sweep', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    fine = [round(0.90 + 0.02 * k, 2) for k in range(21)]
    todo = [v for v in fine if v not in EXISTING]
    if not a.skip_sweep:
        step('fine VDD18 sweep', ['inl_vdd_sweep.py', '--dmm', '2100', '--no-announce', '--vdd'] + [f'{v:.2f}' for v in todo])
    step('worst-case plot', ['vdd_opt_plot.py', '--lo', '0.9', '--hi', '1.3'])
    best = json.load(open(ROOT + 'figures/vdd_opt.json'))['best_vdd']
    print(f'### best VDD18 = {best:.2f} V', flush=True)
    step('Allan deviation', ['allan_fs.py', '--vdd18', f'{best:.2f}', '--duration', '300', '--ref', '60', '--nplc', '1'])
    print(f'### ALL DONE in {(time.time()-t0)/3600:.2f} h, best VDD18 {best:.2f} V', flush=True)
    subprocess.run([os.path.expanduser('~/.claude/announce.sh'),
                    f'DAC VDD optimisation succeeded, best VDD 18 at {best:.2f} volt'])


if __name__ == '__main__':
    main()
