"""Run Keysight ADS on the lab Windows PC (electron-windows, 192.168.169.112, OpenSSH for Windows) from this Linux PC.

Everything goes over ssh/scp (the `electron-windows` entry in ~/.ssh/config); nothing is installed on the Windows side.
The ADS simulator (hpeesofsim.exe) runs a plain-text netlist, and ADS's bundled Python converts the resulting
dataset (.ds) to CSV, which is copied back here.

    python -m edes.modules.ADS.remote check          # is the PC reachable, where is ADS, is the simulator there
    python -m edes.modules.ADS.remote run my.net     # simulate a netlist, CSVs land next to it

Settings: env ADS_HOST (default electron-windows), ADS_HOME (HPEESOF_DIR on Windows; found automatically if unset),
ADS_WORKDIR (Windows scratch folder, default %TEMP%\\edes_ads).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOST = os.environ.get('ADS_HOST', 'electron-windows')
SSH_OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
HERE = Path(__file__).resolve().parent

# PowerShell run on the Windows side: list ADS installs, simulator, bundled python, license settings.
_PROBE_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$c = @()
if ($env:HPEESOF_DIR) { $c += $env:HPEESOF_DIR }
foreach ($root in @('C:\Program Files\Keysight', 'C:\Keysight', 'D:\Keysight', 'C:\Program Files\Agilent')) {
  Get-ChildItem $root -Directory -Filter 'ADS*' | ForEach-Object { $c += $_.FullName } }
$out = @()
foreach ($d in ($c | Select-Object -Unique)) {
  $sim = Join-Path $d 'bin\hpeesofsim.exe'
  $py = @('tools\python\python.exe', 'tools\win32_64\python\python.exe') | ForEach-Object { Join-Path $d $_ } |
        Where-Object { Test-Path $_ } | Select-Object -First 1
  $out += [pscustomobject]@{ home = $d; sim = (Test-Path $sim); python = $py }
}
[pscustomobject]@{
  host = $env:COMPUTERNAME; user = $env:USERNAME; temp = $env:TEMP
  installs = @($out)
  license = @($env:KEYSIGHTD_LICENSE_FILE, $env:AGILEESOFD_LICENSE_FILE, $env:LM_LICENSE_FILE,
              (Get-ItemProperty 'HKCU:\Software\Keysight\EEsof License Configuration').ADS_LICENSE_FILE) -ne $null
  license_expiry = @((Get-ItemProperty 'HKCU:\Software\Keysight\EEsof License Configuration').ADS_LICENSE_FILE |
              Where-Object { Test-Path $_ } | ForEach-Object { Get-Content $_ } | Where-Object { $_ -match '^INCREMENT' } |
              ForEach-Object { ($_ -split '\s+')[4] } | Sort-Object -Unique)
  license_server = @(Get-Process | Where-Object { $_.ProcessName -match '^(lmgrd|agileesofd)$' } |
              ForEach-Object { $_.ProcessName })
  running = @(Get-Process | Where-Object { $_.ProcessName -match '^(ads|hpeesofsim|hpeesofde)$' } |
              ForEach-Object { $_.ProcessName })
} | ConvertTo-Json -Depth 4 -Compress
"""


def _ps(script):
    """Run a PowerShell script on the Windows PC; returns stdout (raises on failure)."""
    import base64
    enc = base64.b64encode(script.encode('utf-16-le')).decode()
    r = subprocess.run(['ssh', *SSH_OPTS, HOST, 'powershell', '-NoProfile', '-NonInteractive',
                        '-EncodedCommand', enc], capture_output=True, text=True, errors='replace', timeout=600)
    if r.returncode:
        raise RuntimeError(f'ssh {HOST} failed ({r.returncode}):\n{r.stderr.strip()}')
    return r.stdout


def check():
    """Reachability + ADS install report (dict). Raises with the ssh error if the PC can't be reached."""
    info = json.loads(_ps(_PROBE_PS).strip().splitlines()[-1])
    if isinstance(info.get('installs'), dict):
        info['installs'] = [info['installs']]
    return info


def ads_home(info=None):
    """The ADS install to use: ADS_HOME, else the newest install that has hpeesofsim.exe."""
    if os.environ.get('ADS_HOME'):
        return os.environ['ADS_HOME']
    good = [i for i in (info or check())['installs'] if i['sim']]
    if not good:
        raise RuntimeError('no ADS install with bin\\hpeesofsim.exe found on the Windows PC')
    return sorted(good, key=lambda i: i['home'])[-1]


def _scp(src, dst):
    r = subprocess.run(['scp', *SSH_OPTS, '-q', src, dst], capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise RuntimeError(f'scp {src} -> {dst} failed:\n{r.stderr.strip()}')


def run(netlist, outdir=None, keep_remote=False):
    """Simulate an ADS netlist on the Windows PC.

    Uploads `netlist` (+ ds2csv.py), runs hpeesofsim through ADS's python, converts the dataset to one CSV per variable block, and
    copies back <outdir>/<stem>.log, <stem>.ds and <stem>_*.csv. Returns the dict of local CSV paths."""
    netlist = Path(netlist).resolve()
    outdir = Path(outdir or netlist.parent); outdir.mkdir(parents=True, exist_ok=True)
    info = check(); inst = ads_home(info)
    home = inst if isinstance(inst, str) else inst['home']
    py = None if isinstance(inst, str) else inst['python']
    stem = netlist.stem
    wd = os.environ.get('ADS_WORKDIR', info['temp'] + '\\edes_ads') + '\\' + time.strftime('%Y%m%d_%H%M%S')
    _ps(f"New-Item -ItemType Directory -Force -Path '{wd}' | Out-Null")
    rwd = wd.replace('\\', '/')
    _scp(str(netlist), f'{HOST}:{rwd}/{stem}.net')
    _scp(str(HERE / 'ds2csv.py'), f'{HOST}:{rwd}/ds2csv.py')
    if not py:
        raise RuntimeError(f'no ADS python under {home}\\tools\\python')
    # ds2csv.py sim: keysight.edatoolbox.ads.CircuitSimulator sets up the simulator environment (HPEESOF_DIR, SIMARCH,
    # PATH with bin and tools\\python, whose python312.dll hpeesofsim loads) and then writes one CSV per data block.
    ps = f"""$ProgressPreference = 'SilentlyContinue'
Set-Location '{wd}'
$env:HPEESOF_DIR = '{home}'
$o = & '{py}' ds2csv.py sim '{stem}.net' 2>&1 | Out-String
$code = $LASTEXITCODE
'@@FILES'; Get-ChildItem -Name; '@@OUT'; $o; '@@CODE'; $code
"""
    txt = _ps(ps)
    files = txt.split('@@FILES')[1].split('@@OUT')[0].split()
    pyout = txt.split('@@OUT')[1].split('@@CODE')[0].strip()
    code = int(txt.split('@@CODE')[1].split()[0])
    got = {}
    for f in files:
        if f.startswith(stem) and f.endswith(('.log', '.ds', '.csv')):
            _scp(f'{HOST}:{rwd}/{f}', str(outdir / f)); got[f] = outdir / f
    if code:
        log = (outdir / f'{stem}.log').read_text(errors='replace') if f'{stem}.log' in got else ''
        raise RuntimeError(f'ADS run failed (exit {code}): {pyout}\n--- simulator log ---\n{log[-3000:]}')
    if not keep_remote:
        _ps(f"Remove-Item -Recurse -Force '{wd}'")
    return got


def _main(argv):
    if not argv or argv[0] == 'check':
        info = check()
        print(json.dumps(info, indent=1))
        try:
            print('-> using', ads_home(info))
        except RuntimeError as e:
            print('->', e)
    elif argv[0] == 'run':
        for k, v in run(argv[1]).items():
            print(v)
    else:
        print(__doc__)


if __name__ == '__main__':
    _main(sys.argv[1:])
