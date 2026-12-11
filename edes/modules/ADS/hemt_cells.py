"""ADS cells for the FHX13LG HEMT and the 175 MHz LNA board, built in the lab workspace on electron-windows.

    python -m edes.modules.ADS.hemt_cells build [--scratch]   # (re)build the cells, fetch their netlists
    python -m edes.modules.ADS.hemt_cells sim                  # simulate IV + LNA S-params, compare with measurements

Cells in D:\\electron_circuits_lib, library detection_circuits (schematic views; HEMT and LNA also get a symbol):
  HEMT_FHX13LG                 Angelov_Model (DC fit to the 12/04 RT IV, fit_angelov.py) + GaAsFET; pins D, G, S
  tb_HEMT_FHX13LG_transfer     DC: I_D vs V_GS (-0.8..-0.3 V) at V_DS 0.2..1.0 V
  tb_HEMT_FHX13LG_output       DC: I_D vs V_DS (0..1 V) at V_GS -0.58..-0.34 V
  LNA_175MHz_board             board as of 12/07 (C_g 0.6 pF, 100 ohm feed, 0.22 uF pad decaps); pins IN, OUT, VG, VDD;
                               VAR1 inside: QL (inductor Q) and Cpar (Cpar_G, extra C at the gate node), calibrated to the
                               measured S21 (QL 8.35, Cpar 1.955 pF); QL 40, Cpar 0 = nominal values
  tb_LNA_175MHz_board          2-port S-params 150-200 MHz + DC op point, bias set in VAR1 (VGS, VDD)
Drawn with real wires, signal flow left to right (de_cells.py checks the drawn connectivity). Inductors are INDQ with Q = 40 at 175 MHz, Mode 1 (constant Q), as in board_model.py.
Capacitances / R_i of the HEMT: datasheet small-signal extraction of amp_model.py (C_gs 0.45 pF, C_gd 0.031 pF,
C_ds 0.29 pF, R_i 5 ohm), linear (Capmod 0).
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from edes.modules.ADS import remote

WORKSPACE = r'D:\electron_circuits_lib'
LIBRARY = 'detection_circuits'
OUT = Path('/home/electron/data/HEMT_ADS_12092026')
FIT = OUT / 'angelov_fit.json'
HERE = Path(__file__).resolve().parent
CELLS = ['HEMT_FHX13LG', 'tb_HEMT_FHX13LG_transfer', 'tb_HEMT_FHX13LG_output', 'LNA_175MHz_board', 'tb_LNA_175MHz_board']
Q_IND = dict(Q='QL', F='175 MHz', Mode='1')
# Board calibration (sim_compare / board_calibration.json): extra gate-node capacitance and inductor Q that reproduce the
# 12/07 measured S21 at 0.52-0.99 mA (1.0 dB rms). Nominal board = QL 40, Cpar 0 (same as board_model.py).
CAL = dict(QL='8.35', Cpar='1.955e-12')


def _two(cell, name, val, nets, xy, angle=0, key=None, extra=None):
    """Two-terminal part: angle 0 = P1 at xy, P2 at xy + (1, 0); -90 = P2 at xy - (0, 1) (vertical, P1 on top)."""
    return dict(lib='ads_rflib', cell=cell, name=name, xy=list(xy), angle=angle,
                params={key or cell: val, **(extra or {})}, nets=nets)


def _ind(name, val, nets, xy, angle=0):
    return _two('INDQ', name, val, nets, xy, angle, key='L', extra=Q_IND)


# Symbols drawn by de_cells (pins must match the schematic ports). HEMT: FET shape with gate (0, 0), drain (1, 1),
# source (1, -1) (its 'HEMT' text sits low-left so the instance annotation lands below the source ground); LNA:
# amplifier triangle with IN (0, 0), OUT (3, 0) and both bias pins on top, VG (1, 1.5), VDD (2, 1.5) (annotation below).
HEMT_SYMBOL = dict(pins=dict(G=[0, 0], D=[1, 1], S=[1, -1]),
                   lines=[[[0, 0], [0.5, 0]], [[0.5, -0.6], [0.5, 0.6]], [[0.5, 0.4], [1, 0.4], [1, 1]],
                          [[0.5, -0.4], [1, -0.4], [1, -1]]],
                   polygons=[[[0.25, 0.1], [0.45, 0], [0.25, -0.1]]],
                   texts=[['HEMT', [0, -1.15], 0.15], ['G', [0.05, 0.12], 0.1], ['D', [1.08, 0.75], 0.1], ['S', [1.08, -0.75], 0.1]])
LNA_SYMBOL = dict(pins=dict(IN=[0, 0], OUT=[3, 0], VG=[1, 1.5], VDD=[2, 1.5]),
                  lines=[[[0.5, 1], [0.5, -1], [2.5, 0], [0.5, 1]], [[0, 0], [0.5, 0]], [[2.5, 0], [3, 0]],
                         [[1, 1.5], [1, 0.75]], [[2, 1.5], [2, 0.25]]],
                  texts=[['LNA', [0.7, 0], 0.2], ['IN', [0.02, 0.12], 0.1], ['OUT', [2.6, 0.12], 0.1],
                         ['VG', [1.08, 1.3], 0.1], ['VDD', [2.08, 1.3], 0.1]])


def hemt_cell(lib):
    fit = json.loads(FIT.read_text())
    model = {k: f'{v:.6g}' for k, v in fit.items() if not k.startswith('_')}
    model.update(Idsmod='0', Igmod='0', Capmod='0', B1='0', Lsb0='0', Vsb2='0', Cgspi='0.45e-12', Cgdpi='0.031e-12',
                 Cds='0.29e-12', Ri='5', Rg='0', Rd='0', Rs='0', Ij='1e-12', Tnom='25')
    # GaAsFET pins: gate (0, 0), drain (0.5, 0.5), source (0.5, -0.5); G port left, D up, S out to the right (Q1's
    # parameter text sits below it)
    return dict(name='HEMT_FHX13LG', symbol=HEMT_SYMBOL,
                ports=[dict(name='D', num=1, xy=[0.5, 1.5]), dict(name='G', num=2, xy=[-1.5, 0]), dict(name='S', num=3, xy=[2.25, -0.5])],
                instances=[dict(lib='ads_rflib', cell='Angelov_Model', name='FHX13LG_RT', xy=[3.5, 1.5], params=model, nets=[]),
                           dict(lib='ads_rflib', cell='GaAsFET', name='Q1', xy=[0, 0], params=dict(Model='FHX13LG_RT'),
                                nets=['D', 'G', 'S'])],
                wires=[dict(pts=[[-1.5, 0], 'Q1.2'], label='G', hidden=True), dict(pts=['Q1.1', [0.5, 1.5]], label='D', hidden=True),
                       dict(pts=['Q1.3', [2.25, -0.5]], label='S', hidden=True)])


def _dut(lib, nets, xy=(0, 0)):
    return dict(lib=lib, cell='HEMT_FHX13LG', name='X1', xy=list(xy), nets=nets)


def iv_tb(lib, kind):
    if kind == 'transfer':
        dc = dict(SweepVar='"VGS"', Start='-0.8', Stop='-0.3', Step='0.005')
        ps = dict(SweepVar='"VDS"', SimInstanceName=['"DC1"', '', '', '', '', ''], Start='0.2', Stop='1.0', Step='0.2')
    else:
        dc = dict(SweepVar='"VDS"', Start='0', Stop='1.0', Step='0.01')
        ps = dict(SweepVar='"VGS"', SimInstanceName=['"DC1"', '', '', '', '', ''], Start='-0.58', Stop='-0.34', Step='0.06')
    # VG -> gate; drain -> I_Probe ID -> VD; HEMT X1 at (3, 0): G (3, 0), D (4, 1), S (4, -1)
    return dict(name=f'tb_HEMT_FHX13LG_{kind}', netlist=True, vars=dict(VGS='-0.55', VDS='0.5'), var_xy=[-1, 5],
                instances=[dict(lib='ads_sources', cell='V_DC', name='VG', xy=[0, 0], angle=-90, params=dict(Vdc='VGS'), nets=['g', 'gnd']),
                           _dut(lib, ['d', 'g', 'gnd'], (3, 0)),
                           dict(lib='ads_rflib', cell='I_Probe', name='ID', xy=[6.25, 2.5], angle=180, nets=['dsup', 'd']),
                           dict(lib='ads_sources', cell='V_DC', name='VD', xy=[8, 1.5], angle=-90, params=dict(Vdc='VDS'), nets=['dsup', 'gnd']),
                           dict(lib='ads_simulation', cell='DC', name='DC1', xy=[-1, -3], params=dc, nets=[]),
                           dict(lib='ads_simulation', cell='ParamSweep', name='Sweep1', xy=[4, -3], params=ps, nets=[])],
                wires=[dict(pts=['VG.1', 'X1.G'], label='g'), dict(pts=['X1.D', [4, 2.5], 'ID.2'], hv='vh', label='d'),
                       ['ID.1', [8, 2.5], 'VD.1']],
                grounds=['VG.2', 'X1.S', 'VD.2'])


def lna_cell(lib):
    """Board as of 12/07, drawn left to right like the board: input network, gate L / C, HEMT, output network;
    gate bias RC ladder in a row above the input, drain feed up from the drain to VDD (top right)."""
    I = [  # input: Rin || Lsh from IN down to A, Cbyp A -> gnd; Cin IN -> B
        _two('R', 'Rin', '1 kOhm', ['IN', 'A'], (-1, -0.5), -90), _ind('Lsh', '27 nH', ['IN', 'A'], (1, -0.5), -90),
        _two('C', 'Cbyp', '1 nF', ['A', 'gnd'], (0, -2), -90), _two('C', 'Cin', '1 nF', ['IN', 'B'], (3.25, 0)),
        # gate bias ladder (row y = 3): VG - Cgpad - Rb1 - GF (Cgf) - Rb2 (vertical) - B
        _two('C', 'Cgpad', '0.22 uF', ['VG', 'gnd'], (0, 3), -90), _two('R', 'Rb1', '1 MOhm', ['VG', 'GF'], (1, 3)),
        _two('C', 'Cgf', '1 nF', ['GF', 'gnd'], (3, 3), -90), _two('R', 'Rb2', '1 MOhm', ['GF', 'B'], (5, 3), -90),
        # gate
        _ind('Lg', '270 nH', ['B', 'G'], (6, 0)), _two('C', 'Cg', '0.6 pF', ['G', 'gnd'], (8.5, 0), -90),
        _two('C', 'Cpar_G', 'Cpar', ['G', 'gnd'], (10, 0), -90),
        dict(lib=lib, cell='HEMT_FHX13LG', name='X1', xy=[11.5, 0], nets=['D', 'G', 'gnd']),   # G (11.5, 0), D (12.5, 1)
        # drain feed: Rfeed up from D, Lfeed - K2 (Ck2) - Lpad - VDD (Cdpad) along y = 4.5
        _two('R', 'Rfeed', '100 Ohm', ['D', 'K'], (12.5, 2), 90), _ind('Lfeed', '820 nH', ['K', 'K2'], (13.5, 4.5)),
        _two('C', 'Ck2', '1 nF', ['K2', 'gnd'], (16, 4.5), -90), _ind('Lpad', '820 nH', ['K2', 'VDD'], (17, 4.5)),
        _two('C', 'Cdpad', '0.22 uF', ['VDD', 'gnd'], (19.5, 4.5), -90),
        # output along y = 1: Cdc - E - (Rd || Ld) - F (Cout) - Lout - OUT
        _two('C', 'Cdc', '1 nF', ['D', 'E'], (14, 1)), _two('R', 'Rd', '100 Ohm', ['E', 'F'], (17, 1)),
        _ind('Ld', '18 nH', ['E', 'F'], (17, -0.5)), _two('C', 'Cout', '4.3 pF', ['F', 'gnd'], (20.5, 1), -90),
        _ind('Lout', '180 nH', ['F', 'OUT'], (21.5, 1))]
    W = [[[-2, 0], [0, 0], 'Cin.1'], [[0, 0], [0, -0.5]], ['Rin.1', 'Lsh.1'], ['Rin.2', 'Lsh.2'], [[0, -1.5], 'Cbyp.1'],
         dict(pts=['Cin.2', 'Lg.1'], label='B'), [[5, 0], 'Rb2.2'],
         [[-2, 3], 'Cgpad.1', 'Rb1.1'], dict(pts=['Rb1.2', 'Cgf.1', 'Rb2.1'], label='GF'),
         dict(pts=['Lg.2', 'Cg.1', 'Cpar_G.1', 'X1.G'], label='G'),
         dict(pts=['X1.D', 'Rfeed.1'], label='D'), ['Rfeed.2', [12.5, 4.5], 'Lfeed.1'], ['Lfeed.2', 'Ck2.1', 'Lpad.1'],
         ['Lpad.2', 'Cdpad.1', [21, 4.5]],
         ['X1.D', 'Cdc.1'], ['Cdc.2', [16, 1], 'Rd.1'], [[16, 1], [16, -0.5], 'Ld.1'], ['Ld.2', [19, -0.5], [19, 1]],
         ['Rd.2', 'Cout.1', 'Lout.1'], ['Lout.2', [24, 1]]]
    return dict(name='LNA_175MHz_board', symbol=LNA_SYMBOL, vars=dict(CAL), var_xy=[7, 4],
                ports=[dict(name='IN', num=1, xy=[-2, 0]), dict(name='OUT', num=2, xy=[24, 1]),
                       dict(name='VG', num=3, xy=[-2, 3]), dict(name='VDD', num=4, xy=[21, 4.5])],
                instances=I, wires=W,
                grounds=['Cbyp.2', 'Cgpad.2', 'Cgf.2', 'Cg.2', 'Cpar_G.2', 'X1.S', 'Ck2.2', 'Cdpad.2', 'Cout.2'])


def lna_tb(lib):
    sp = dict(Start='150 MHz', Stop='200 MHz', Step='0.1 MHz', CalcNoise='yes')
    # LNA X1 at (2, 0): IN (2, 0), OUT (5, 0), VG (3, 1.5), VDD (4, 1.5); VG supply top left, VD (via I_Probe) top right
    return dict(name='tb_LNA_175MHz_board', netlist=True, vars=dict(VGS='-0.529', VDD='0.6'), var_xy=[-1, 5],
                instances=[dict(lib='ads_simulation', cell='Term', name='Term1', xy=[0, 0], angle=-90, params=dict(Num='1', Z='50 Ohm'), nets=['in', 'gnd']),
                           dict(lib=lib, cell='LNA_175MHz_board', name='X1', xy=[2, 0], nets=['in', 'out', 'vg', 'vdd']),
                           dict(lib='ads_simulation', cell='Term', name='Term2', xy=[7.5, 0], angle=-90, params=dict(Num='2', Z='50 Ohm'), nets=['out', 'gnd']),
                           dict(lib='ads_sources', cell='V_DC', name='VG', xy=[0.5, 2.5], angle=-90, params=dict(Vdc='VGS'), nets=['vg', 'gnd']),
                           dict(lib='ads_rflib', cell='I_Probe', name='ID', xy=[5.25, 2.5], angle=180, nets=['vdds', 'vdd']),
                           dict(lib='ads_sources', cell='V_DC', name='VD', xy=[7.5, 2.5], angle=-90, params=dict(Vdc='VDD'), nets=['vdds', 'gnd']),
                           dict(lib='ads_simulation', cell='S_Param', name='SP1', xy=[-1, -3.5], params=sp, nets=[]),
                           dict(lib='ads_simulation', cell='DC', name='DC1', xy=[4, -3.5], params=dict(SweepVar='', Start='', Stop='', Step=''), nets=[])],
                wires=[dict(pts=['Term1.1', 'X1.IN'], label='in'), dict(pts=['X1.OUT', 'Term2.1'], label='out'),
                       dict(pts=['X1.VG', [3, 2.5], 'VG.1'], hv='vh', label='vg'), dict(pts=['X1.VDD', [4, 2.5], 'ID.2'], hv='vh', label='vdd'),
                       ['ID.1', 'VD.1']],
                grounds=['Term1.2', 'Term2.2', 'VG.2', 'VD.2'])


def spec(workspace=WORKSPACE, lib=LIBRARY, netlist_dir='nets'):
    return dict(workspace=workspace, library=lib, replace=CELLS, netlist_dir=netlist_dir,
                cells=[hemt_cell(lib), iv_tb(lib, 'transfer'), iv_tb(lib, 'output'), lna_cell(lib), lna_tb(lib)])


def build(scratch=False):
    """Build the cells on electron-windows; returns the builder log. Netlists land in OUT/ads/ (scratch: OUT/ads/scratch/)."""
    info = remote.check(); inst = remote.ads_home(info)
    home, py = (inst, None) if isinstance(inst, str) else (inst['home'], inst['python'])
    wd = info['temp'] + '\\edes_de'
    ws = (info['temp'] + '\\edes_de_scratch_wrk') if scratch else WORKSPACE
    s = spec(ws, 'scratch_lib' if scratch else LIBRARY, wd + '\\nets')
    remote._ps(f"New-Item -ItemType Directory -Force -Path '{wd}\\nets' | Out-Null")
    if scratch:
        remote._ps(f"""$env:HPEESOF_DIR = '{home}'
if (-not (Test-Path '{ws}')) {{ & '{py}' -c "import keysight.ads.de as de; w=de.create_workspace(r'{ws}'); w.open(); de.create_new_library('scratch_lib', r'{ws}\\scratch_lib'); w.add_library('scratch_lib', r'{ws}\\scratch_lib', de.LibraryMode.SHARED); w.close()" }}""")
    dest = OUT / 'ads' / ('scratch' if scratch else '')
    dest.mkdir(parents=True, exist_ok=True)
    sp = dest / 'cells_spec.json'; sp.write_text(json.dumps(s, indent=1))
    rwd = wd.replace('\\', '/')
    remote._scp(str(HERE / 'de_cells.py'), f'{remote.HOST}:{rwd}/de_cells.py')
    remote._scp(str(sp), f'{remote.HOST}:{rwd}/cells_spec.json')
    txt = remote._ps(f"""$env:HPEESOF_DIR = '{home}'
Set-Location '{wd}'
& '{py}' de_cells.py cells_spec.json 2>&1 | Where-Object {{ $_ -notmatch 'simJobManager|^returning|Tcl interp' }} | Out-String -Width 400
'@@CODE'; $LASTEXITCODE""")
    log, code = txt.split('@@CODE')
    print(log)
    if int(code.split()[0]):
        raise RuntimeError('cell build failed (log above)')
    for c in s['cells']:
        if c.get('netlist'):
            remote._scp(f"{remote.HOST}:{rwd}/nets/{c['name']}.net", str(dest / f"{c['name']}.net"))
    return log


def set_vars(net_text, **vals):
    """Replace top-level VAR assignments (lines 'NAME=value') in a generated netlist."""
    for k, v in vals.items():
        net_text, n = re.subn(rf'(?m)^{k}=.*$', f'{k}={v}', net_text)   # also inside a subcircuit define
        if not n:
            raise KeyError(k)
    return net_text


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'spec'])
    ap.add_argument('--scratch', action='store_true', help='build in a scratch workspace on the Windows PC instead')
    a = ap.parse_args()
    if a.cmd == 'spec':
        print(json.dumps(spec(), indent=1))
    else:
        build(a.scratch)
