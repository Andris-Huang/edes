# ADS: Keysight ADS simulations on electron-windows

This folder runs Keysight ADS 2025 on the lab Windows PC from the Linux PC. The Windows PC is
`electron-windows`, at 192.168.169.112.

Everything goes over ssh/scp. Nothing is installed on the Windows side, and no ADS GUI is needed.

| File | Runs on | What it does |
|---|---|---|
| `remote.py` | Linux | `check`: finds the ADS install, its Python, the license file and its expiry date. `run`: uploads a netlist, simulates it and copies the results back. |
| `ds2csv.py` | Windows, under ADS's own Python | Starts the simulator through `keysight.edatoolbox`, then writes one CSV per data block. |
| `hemt_amp.py` | Linux | Netlist of the 175 MHz HEMT amplifier, a selftest, and a comparison with the Python board model. |
| `de_cells.py` | Windows, under ADS's own Python | Builds schematic cells (and symbols) in an ADS workspace from a JSON spec, through `keysight.ads.de`, drawn with real orthogonal wires from a hand layout (connectivity checked against the intended nets before saving), and writes their netlists. |
| `hemt_cells.py` | Linux | Spec of the HEMT / LNA cells in `D:\electron_circuits_lib` → `detection_circuits`; `build` (re)creates them and fetches the netlists. |

## One-time setup (done 2026-12-06)

- **SSH entry:** `~/.ssh/config` has this entry:
  ```
  Host electron-windows
      Hostname 192.168.169.112
      User electron
      IdentityFile ~/.ssh/id_electron_windows
      IdentitiesOnly yes
  ```
- **Key on the Windows side:** the public key is in `C:\Users\electron\.ssh\authorized_keys`. This PC's
  `sshd_config` has the `Match Group administrators` block commented out, so Windows reads only this per-user
  file, even for an admin account. The file must be accessible only to electron, SYSTEM and Administrators.
- **Test:** this should print `ELECTRON-WINDOWS` without asking for a password.
  ```
  ssh -o BatchMode=yes electron-windows hostname
  ```

## Running

Run everything in env `e`, from the edes repo root:

```bash
cd /home/electron/edes
PY=/home/electron/miniconda3/envs/e/bin/python

# 1. Check the PC is reachable and ADS is usable.
$PY -m edes.modules.ADS.remote check
#    Look at "license_expiry" (must be in the future) and "license_server" (agileesofd/lmgrd should be running).

# 2. Simulate any ADS netlist. The CSV, .ds and .log files land next to the netlist.
$PY -m edes.modules.ADS.remote run /path/to/circuit.net

# 3. HEMT amplifier (175 MHz, 2nd stage)
$PY -m edes.modules.ADS.hemt_amp netlist          # print the netlist only (no ssh needed)
$PY -m edes.modules.ADS.hemt_amp selftest         # check the VCCS sign and pin order: expect S21 = -2
$PY -m edes.modules.ADS.hemt_amp sim --id 1e-3    # board S-params at I_D = 1 mA, ADS vs board_model.py
```

Run `selftest` once before the first `sim`, to confirm the controlled-current-source sign and pin order:
- S21 = +2 means the sign is reversed: pass `sign=-1` to `board_netlist`.
- S21 ≈ 0 means the control and output pins are swapped.

`sim` saves the netlist, the CSVs and `ads_vs_python_<I>mA.png` to
`/home/electron/data/HEMT_amp_175MHz_12042026/ads/` (change it with `--out`). It also opens the plot in a
window, where Ctrl+C copies it.

From Python:

```python
from edes.modules.ADS import remote, hemt_amp as H
csvs = remote.run('circuit.net')                    # {filename: local path}
f, S = H.read_s(csvs)                               # S[n_freq, 2, 2]
net = H.board_netlist({'C_out': 3.9e-12}, gm=0.017, gds=0.0025, f=(100e6, 250e6, 0.5e6))
f, S_ads, S_py = H.sim(itg=1e-3, p={'C_g': 0.8e-12})
```

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ADS_HOST` | `electron-windows` | ssh host |
| `ADS_HOME` | newest `C:\Program Files\Keysight\ADS*` that contains `bin\hpeesofsim.exe` | ADS install (`HPEESOF_DIR`) |
| `ADS_WORKDIR` | `%TEMP%\edes_ads` | Windows scratch folder. Each run gets its own timestamped subfolder, deleted afterwards unless `keep_remote=True`. |

## Netlist notes

- Values are in plain SI units.
- Ports: `Port:P1 node 0 Num=1 Z=50`.
- S-parameter sweep: `S_Param:SP1 CalcS=yes Start=... Stop=... Step=...`.
- A VCCS needs `#uselib "ckt" , "VCCS"` on the line before it. Without it, ADS fails with "instance of an
  undefined model `VCCS'".
- Inductors are written with a series `R=2*pi*freq*L/Q`, so Q is the same at every frequency, as in
  `board_model.py`. This expression has not yet been checked against ADS.
- The HEMT is small-signal only (g_m, g_ds, C_gs, C_gd, C_ds, R_i) and has no channel noise. A noise figure
  from ADS therefore counts only the passive losses.

## Cells in electron_circuits_lib (2026-12-09)

`python -m edes.modules.ADS.hemt_cells build` (re)creates these cells in `D:\electron_circuits_lib`, library `detection_circuits`
(only the cells it owns; `--scratch` builds in a throw-away workspace instead, netlists to `ads/scratch/`).
Schematics are drawn left to right like the board (input, gate, HEMT, output; gate bias row on top, drain feed up to VDD),
with real wires; the HEMT symbol is a FET (G, D, S), the LNA symbol an amplifier triangle (IN, OUT, VG and VDD on top):

| Cell | What |
|---|---|
| `HEMT_FHX13LG` (+ symbol) | Angelov_Model (DC fit to the 12/04 RT IV) + GaAsFET; pins D, G, S |
| `tb_HEMT_FHX13LG_transfer`, `tb_HEMT_FHX13LG_output` | DC sweeps of the HEMT |
| `LNA_175MHz_board` (+ symbol) | the 175 MHz board as of 12/07; VAR1 inside: `QL` (inductor Q), `Cpar` (extra gate-node C), calibrated to the measured S21 (8.35, 1.955 pF); nominal = 40, 0 |
| `tb_LNA_175MHz_board` | S-params 150-200 MHz + DC op point; bias in VAR1 (VGS, VDD) |

Fit, simulations and figures: `/home/electron/data/HEMT_ADS_12092026/` (`fit_angelov.py`, `sim_compare.py`).
The ADS GUI must reload the library (or reopen the workspace) to show cells built from outside, and a cell that is open
in the GUI is locked: close it before `build`.

Headless wiring (keysight.ads.de): `add_wire` alone does NOT connect anything. ADS extracts wire connectivity only when
a wire label is added (it then re-extracts the whole design and replaces the wire objects, so old wire handles die).
`de_cells.py` therefore draws all plain wires first and labelled ones last; a cell without visible labels gets a hidden
one. Wires only connect at end points, so polylines are split at every junction.

## Known issues

- **License renewed 2026-12-08** (`C:\Program Files\Keysight\27410194_20261208145229.lic`, expires 08-dec-2027, agileesofd/lmgrd running).
- **Do not start `hpeesofsim.exe` by hand.** It exits with 0xC0000135 (DLL not found) unless `tools\python`
  is on PATH. `ds2csv.py` launches it through `keysight.edatoolbox`, which sets up the environment.
