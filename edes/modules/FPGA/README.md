# FPGA — XEM7001 command-line flow

RTL simulation → bitstream → USB programming for the Opal Kelly XEM7001-A15
(`xc7a15tftg256-1`), using Vivado 2025.2 (xsim) and FrontPanel 6.0.

```
FPGA/
├── xem                      # the CLI (all commands below)
├── config/                  # shared defaults — edit here, not per project
│   ├── flow.conf            # Vivado path, FPGA part, FrontPanel paths, sim/build defaults
│   ├── build.tcl            # Vivado non-project synth/impl/bitstream script
│   ├── program.py           # FrontPanel USB programming / device listing
│   ├── xem7001.xdc          # full XEM7001 pin map (copied into new projects)
│   ├── templates/           # top.v, top_tb.v, project.conf used by `xem new`
│   └── frontpanel/          # vendored from FrontPanel SDK 6.0.0-rc3
│       ├── hdl/             #   FrontPanelHDL/XEM7001-A15/Vivado-2021 (synthesis)
│       ├── sim/             #   Simulation/USB2/Verilog (behavioral host model)
│       └── api/             #   ok.py + _ok.so (libokFrontPanel.so is in /usr/local/lib)
└── projects/
    └── counters_example/    # Opal Kelly Counters sample + testbench
```

Optional: `ln -s ~/edes/edes/modules/FPGA/xem ~/.local/bin/xem` to call `xem` from anywhere.

## Workflow

### Simple flow

```bash
cd ~/edes/edes/modules/FPGA
./xem sim    my_design.v my_design_tb.v   # simulate .v file(s) directly; testbench last (its first module is the sim top)
./xem deploy projects/my_design           # build the bitstream and send it to the board over USB
```

### Complete flow

```bash
cd ~/edes/edes/modules/FPGA
./xem new my_design                # -> projects/my_design/{my_design.v, my_design_tb.v, xem7001.xdc, project.conf}
# edit the .v / tb / .xdc
./xem sim     projects/my_design   # RTL sim; prints $display output, PASS/FAIL
./xem sim     projects/my_design -gui      # same, in the xsim waveform GUI
./xem build   projects/my_design   # -> projects/my_design/build/my_design.bit (+ timing/util reports)
./xem program projects/my_design   # load the built .bit over USB
./xem deploy  projects/my_design   # build + program
./xem list                         # connected boards
./xem clear                        # erase the FPGA configuration (e.g. before unplugging)
./xem clean   projects/my_design   # delete build/ and sim_build/
```

`xem new` also accepts a path (`./xem new ~/somewhere/foo`), so projects can live
outside `projects/`.

## Project conventions

A project is just a folder:

| file | role |
|------|------|
| `*.v`, `*.sv`, `*.vhd` | design sources |
| `*_tb.v`, `tb_*.v` (also `.sv`) | testbench — simulated, never synthesized |
| `*.xdc` | constraints |
| `project.conf` (optional) | `TOP=`, `TB_TOP=`, `SIM_TIME=`, `XEM_PART=` overrides |

Without `project.conf`, the synthesis top is the module nobody else instantiates
and the sim top is the first module in the (single) testbench file.

Generated output (`build/`, `sim_build/`) stays inside the project and is git-ignored.
Old waveforms: `xsim -gui projects/my_design/sim_build/<tb>.wdb`.

If a design uses `okHost`, FrontPanel files are added automatically:
the behavioral host model for sim (testbench does `` `include "okHostCalls.v" ``
and calls `SetWireInValue`, `UpdateWireIns`, `UpdateWireOuts`, `GetWireOutValue`,
`ActivateTriggerIn`, `ReadFromPipeOut`, …) and the encrypted netlists for synthesis.

Constraints: `xem7001.xdc` maps every board pin. If you drop ports from your top,
delete the matching lines from the project's copy.

## Talking to the design from Python

```python
import sys; sys.path.insert(0, "/home/electron/edes/edes/modules/FPGA/config/frontpanel/api")
import ok
dev  = ok.FrontPanelDevices().Open()          # or .Open("2526001H8Q")
dev.ConfigureFPGA(".../build/my_design.bit")  # if not already programmed
port = dev.GetFPGADataPortClassic()           # FrontPanel 6.0: endpoints live here
port.SetWireInValue(0x00, 0xA500); port.UpdateWireIns()
port.UpdateWireOuts(); print(port.GetWireOutValue(0x20))
```

Error codes are `ok.ErrorCode.<Name>` (6.0 API).

## Gotchas

- `okLibrary.v` leaves `` `default_nettype none `` active; encrypted FrontPanel
  netlists read after it fail with `[Synth 8-5809] Error generated from encrypted envelope`.
  `xem build` orders files to avoid this — remember it in GUI projects too.
- FPGA configuration is volatile: lost on power cycle.
- Moving to a new Vivado or FrontPanel version: update `config/flow.conf` and/or
  refresh `config/frontpanel/` from the new SDK.
