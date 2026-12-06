"""Record a NanoVNA trace as an ARTIQ run, with the device under test and the measuring configuration.

Used by the Save button of ``live_sparam.py`` and of the dashboard applet ``vna_live`` (2026-11-24).
One save =

1. a data folder ``/home/electron/data/VNA_data/artiq_<RID>_<YYYYMMDD>_<HHMMSS>/`` (named like the RFSoC
   capture folders) with
     ``sparam.csv``   S11, S21, freq (the CSV format VNA_utils / GUI_fit_* read)
     ``sparam.npz``   freq, averaged S11/S21 (calibrated, complex), every sweep of the averaging buffer
                      (calibrated AND raw = uncorrected, so a different calibration can be applied later)
     ``meta.json``    sweep, calibration (path + sha256 + frozen copy), instrument (-> its JSON), measuring
                      configuration (port coupling, hot-end connection + target), conditions, notes, fit
     ``sparam_rid<RID>.png``  the trace (|S| dB, phase, Smith) with the configuration in the title
2. an ARTIQ run (experiment ``VNARecord``, ``experiment_sequences/instruments/vna_record.py``, pipeline
   ``vna``, no hardware): it gets the RID, stores the trace + every setting as datasets in its .h5, so
   ``run_db`` indexes it like any other run::

       python run_db.py vna                                   # every VNA record
       python run_db.py find class=VNARecord vna.instrument=Helical_resonator_v1 --cols vna.f0_Hz,vna.Ql
3. the instrument file ``setup_configs/components/<instrument>.json`` gets a ``measurements`` entry (RID,
   data folder, configuration, calibration, fit) and, if asked, its ``measured`` f0 / Q are updated.

Master not reachable -> the folder stays ``VNA_data/pending_<stamp>/`` and can be recorded later::

    python -m edes.modules.VNA.vna_record register /home/electron/data/VNA_data/pending_20261124_153012
    python -m edes.modules.VNA.vna_record new Helical_resonator_v1 --kind helical_resonator
    python -m edes.modules.VNA.vna_record list                # instruments in setup_configs/components

Python 3.8 compatible (the dashboard applets run in the artiq env); no pynanovna / Qt import here.
"""
import argparse
import datetime
import glob
import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time

import numpy as np

VNA_ROOT = os.environ.get("VNA_DATA", "/home/electron/data/VNA_data")
ARTIQ_ROOT = "/home/electron/artiq/experiment/artiq-master"
REPO = os.path.join(ARTIQ_ROOT, "repository")
COMPONENTS_DIR = os.path.join(REPO, "setup_configs", "components")
OPTIONS_FILE = os.path.join(COMPONENTS_DIR, "_vna_options.json")
RUN_DB = os.path.join(REPO, "experiment_sequences", "image_current", "run_db.py")
EXP_FILE = "experiment_sequences/instruments/vna_record.py"      # relative to the repository
EXP_CLASS = "VNARecord"
PIPELINE = "vna"
ARTIQ_PY = "/home/electron/miniconda3/envs/artiq/bin/python"
MASTER = ("::1", 3251)
Z0 = 50.0

PORT_COUPLING_PRESETS = ["pin coupled", "coil coupled"]
HOT_END_PRESETS = ["Connected to trap", "open"]
KINDS = ["helical_resonator", "resonator", "trap", "filter", "cable", "amplifier", "other"]

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


# =============================================================================== small helpers
def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def write_json(path, obj):
    """Atomic JSON write (tmp + rename), so a reader never sees half a file."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _num(x):
    """float or None (NaN / inf -> None) for JSON"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_db():
    """the ARTIQ run index module (repository/experiment_sequences/image_current/run_db.py)"""
    if "run_db" not in sys.modules:
        spec = importlib.util.spec_from_file_location("run_db", RUN_DB)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["run_db"] = mod
    return sys.modules["run_db"]


# =============================================================================== instruments (components)
def component_path(name):
    return os.path.join(COMPONENTS_DIR, name + ".json")


def list_components():
    """[(name, path, kind)] of setup_configs/components/*.json (files starting with '_' are not components)"""
    out = []
    for p in sorted(glob.glob(os.path.join(COMPONENTS_DIR, "*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name.startswith("_"):
            continue
        d = read_json(p, {}) or {}
        out.append((d.get("name", name), p, d.get("kind", "")))
    return out


def _geometry_template(kind):
    if kind == "helical_resonator":
        return {
            "_todo": "fill in",
            "coil_inner_diameter_mm": None, "coil_length_mm": None, "n_turns": None, "pitch_mm": None,
            "wire_diameter_mm": None, "wire_material": None,
            "shield_inner_diameter_mm": None, "shield_length_mm": None, "shield_material": None,
            "coil_to_shield_gap_mm": None, "cold_end": None, "hot_end": None,
            "coupling_element": None, "photos": [], "drawings": [],
        }
    if kind == "trap":
        return {
            "_todo": "fill in",
            "substrate": None, "pcb_thickness_in": None, "electrode_gap_in": None,
            "electrodes": {"rf": [], "dc": [], "notes": ""},
            "mount": None, "wiring": None, "photos": [], "drawings": [],
        }
    return {"_todo": "fill in", "photos": [], "drawings": []}


def new_component(name, kind="helical_resonator", description=""):
    """Create setup_configs/components/<name>.json (skeleton: geometry / designed / measured to be completed).
    Returns its path. Refuses to overwrite an existing file."""
    if not _NAME_RE.match(name or ""):
        raise ValueError("instrument name %r: use letters, digits and _ . + - only" % (name,))
    path = component_path(name)
    if os.path.exists(path):
        raise FileExistsError(path)
    os.makedirs(COMPONENTS_DIR, exist_ok=True)
    t = now_iso()
    write_json(path, {
        "schema": "edes.component/1",
        "name": name,
        "kind": kind,
        "description": description,
        "created": t,
        "updated": t,
        "geometry": _geometry_template(kind),
        "designed": {"f0_Hz": None, "Q": None, "R_ohm": None, "L_H": None, "C_F": None, "Z0_ohm": None,
                     "notes": ""},
        "measured": {"f0_Hz": None, "Ql": None, "Qc": None, "Qi": None, "R_ohm": None, "L_H": None,
                     "C_F": None, "source_rid": None, "date": None, "conditions": "", "notes": ""},
        "measurements": [],
    })
    return path


def _add_measurement(name, entry, update_measured):
    path = component_path(name)
    if not os.path.exists(path):
        new_component(name, kind="other")
    d = read_json(path)
    if d is None:
        raise ValueError("cannot read %s (invalid JSON?)" % path)
    ms = d.setdefault("measurements", [])
    ms[:] = [m for m in ms if not (entry.get("rid") is not None and m.get("rid") == entry["rid"])]
    ms.append(entry)
    if update_measured and entry.get("f0_Hz") is not None:
        m = d.setdefault("measured", {})
        m.update({k: entry.get(k) for k in ("f0_Hz", "Ql", "Qc", "Qi")})
        m.update({"source_rid": entry.get("rid"), "date": entry.get("date"),
                  "conditions": entry.get("conditions", ""), "port_coupling": entry.get("port_coupling"),
                  "Z_port_at_f0_ohm": entry.get("Z_port_at_f0_ohm"),
                  "fit_method": "live_sparam |S11| magnitude fit, %s-coupled assumed"
                                % entry.get("coupling_branch")})
    d["updated"] = now_iso()
    write_json(path, d)
    return path


# =============================================================================== remembered options
def load_options():
    o = read_json(OPTIONS_FILE, {}) or {}
    pc = o.get("port_coupling") or []
    he = o.get("hot_end") or []
    o["port_coupling"] = PORT_COUPLING_PRESETS + [x for x in pc if x not in PORT_COUPLING_PRESETS]
    o["hot_end"] = HOT_END_PRESETS + [x for x in he if x not in HOT_END_PRESETS]
    o.setdefault("last", {})
    return o


def remember_choices(ch):
    """New port-coupling / hot-end options are kept for the next save; the last choices are the defaults."""
    try:
        os.makedirs(COMPONENTS_DIR, exist_ok=True)
        o = load_options()
        for k in ("port_coupling", "hot_end"):
            v = (ch.get(k) or "").strip()
            if v and v not in o[k]:
                o[k].append(v)
        o["last"] = {k: ch.get(k) for k in ("instrument", "port_coupling", "hot_end", "hot_end_target",
                                            "conditions", "params", "update_measured")}
        write_json(OPTIONS_FILE, o)
    except OSError as e:
        print("!!! could not store the VNA save options (%r)" % (e,))


# =============================================================================== snapshot -> data folder
def z_port(s11):
    s11 = np.asarray(s11, dtype=complex)
    return Z0 * (1 + s11) / (1 - s11)


def _stamp_dir(stamp):
    return os.path.join(VNA_ROOT, "pending_%s" % stamp)


def write_staging(snap, ch):
    """Write the data + meta.json to VNA_data/pending_<stamp>/. Returns (dir, stamp)."""
    os.makedirs(VNA_ROOT, exist_ok=True)
    t = datetime.datetime.now()
    stamp = t.strftime("%Y%m%d_%H%M%S")
    d = _stamp_dir(stamp)
    while os.path.exists(d):                                 # two saves within one second
        t += datetime.timedelta(seconds=1)
        stamp = t.strftime("%Y%m%d_%H%M%S")
        d = _stamp_dir(stamp)
    os.makedirs(d)

    freq = np.asarray(snap["freq"], dtype=float)
    s11 = np.asarray(snap["s11"], dtype=complex)
    s21 = np.asarray(snap["s21"], dtype=complex)
    import pandas as pd
    pd.DataFrame({"S11": s11, "S21": s21, "freq": freq}).to_csv(os.path.join(d, "sparam.csv"), index=False)
    arrays = {"freq": freq, "s11": s11, "s21": s21}
    for k in ("s11_sweeps", "s21_sweeps", "raw_s11_sweeps", "raw_s21_sweeps"):
        if snap.get(k) is not None:
            arrays[k] = np.asarray(snap[k], dtype=complex)
    np.savez(os.path.join(d, "sparam.npz"), **arrays)

    cal = snap.get("cal_path")
    cal_info = {"file": os.path.abspath(cal) if cal else None, "sha256": None, "frozen_copy": None,
                "range_Hz": [snap.get("cal_lo"), snap.get("cal_hi")], "points": snap.get("cal_points")}
    if cal and os.path.isfile(cal):
        try:
            cal_info["sha256"], cal_info["frozen_copy"] = run_db().freeze_file(cal)   # content-addressed copy
        except Exception as e:
            print("!!! calibration file not frozen (%r); recording its sha256 only" % (e,))
            cal_info["sha256"] = sha256_file(cal)

    fit = dict(snap.get("fit") or {})
    if fit.get("f0_Hz") is not None and len(freq):
        i0 = int(np.argmin(np.abs(freq - fit["f0_Hz"])))
        z = z_port(s11[i0])
        fit["Z_port_at_f0_ohm"] = [_num(z.real), _num(z.imag)]
    inst = ch.get("instrument") or ""
    meta = {
        "schema": "edes.vna_record/1",
        "rid": None,
        "stamp": stamp,
        "time": t.isoformat(timespec="seconds"),
        "data_dir": d,
        "files": {"csv": "sparam.csv", "npz": "sparam.npz", "figure": None},
        "instrument": {"name": inst, "json": component_path(inst) if inst else None},
        "configuration": {
            "params_measured": list(ch.get("params") or []),
            "port_coupling": ch.get("port_coupling"),
            "hot_end": ch.get("hot_end"),
            "hot_end_target": ch.get("hot_end_target") or None,
            "conditions": ch.get("conditions", ""),
            "notes": ch.get("notes", ""),
        },
        "calibration": cal_info,
        "sweep": {"start_Hz": snap.get("start"), "stop_Hz": snap.get("stop"), "points": len(freq),
                  "averages": snap.get("averages"), "averages_requested": snap.get("avg_requested")},
        "fit": {k: (_num(v) if not isinstance(v, (str, list)) else v) for k, v in fit.items()},
        "update_measured": bool(ch.get("update_measured", True)),
        "vna": snap.get("vna_info"),
        "software": {"source": snap.get("source"), "host": socket.gethostname(),
                     "recorder": os.path.abspath(__file__)},
    }
    write_json(os.path.join(d, "meta.json"), meta)
    return d, stamp


# =============================================================================== ARTIQ
_SUBMIT = r"""
import json, sys
from sipyco.pc_rpc import Client
a = json.load(sys.stdin)
c = Client(a["host"], a["port"], "master_schedule", timeout=a["timeout"])
try:
    rid = c.submit(a["pipeline"], a["expid"], 0, None, False)
finally:
    c.close_rpc()
print("RID=%d" % rid)
"""


def submit_record(staging_dir, stamp, timeout=15):
    """Submit VNARecord to the ARTIQ master (pipeline 'vna'); returns the RID."""
    expid = {"log_level": 30, "file": EXP_FILE, "class_name": EXP_CLASS, "repo_rev": None,
             "arguments": {"staging_dir": staging_dir, "stamp": stamp}}
    payload = json.dumps({"host": MASTER[0], "port": MASTER[1], "timeout": timeout,
                          "pipeline": PIPELINE, "expid": expid})
    p = subprocess.run([ARTIQ_PY, "-I", "-c", _SUBMIT], input=payload, capture_output=True, text=True,
                       timeout=timeout + 10, cwd="/")
    m = re.search(r"RID=(\d+)", p.stdout)
    if p.returncode != 0 or not m:
        raise RuntimeError("ARTIQ submit failed: %s" % (p.stderr.strip().splitlines()[-1:] or p.stdout,))
    return int(m.group(1))


def final_dir(rid, stamp):
    return os.path.join(VNA_ROOT, "artiq_%d_%s" % (rid, stamp))


def finalize(staging_dir, stamp, rid):
    """pending_<stamp> -> artiq_<RID>_<stamp> (the experiment may have renamed it already), RID into
    meta.json, the figure, and the measurement entry in the instrument's JSON. Returns the final folder."""
    dst = final_dir(rid, stamp)
    if not os.path.isdir(dst):
        try:
            os.rename(staging_dir, dst)
        except FileNotFoundError:
            pass                                             # VNARecord renamed it first
    for _ in range(50):
        if os.path.isfile(os.path.join(dst, "meta.json")):
            break
        time.sleep(0.1)
    mp = os.path.join(dst, "meta.json")
    meta = read_json(mp)
    if meta is None:
        raise RuntimeError("meta.json missing in %s" % dst)
    meta["rid"] = rid
    meta["data_dir"] = dst
    try:
        meta["files"]["figure"] = save_figure(dst, meta)
    except Exception as e:
        print("!!! figure not saved (%r)" % (e,))
    write_json(mp, meta)

    inst = (meta.get("instrument") or {}).get("name")
    if inst:
        cfg, fit, cal = meta["configuration"], meta.get("fit") or {}, meta["calibration"]
        entry = {
            "rid": rid, "date": meta["time"], "data_dir": dst, "meta_json": mp,
            "h5": "run_db.h5_path(%d)" % rid,
            "params": cfg.get("params_measured"),
            "port_coupling": cfg.get("port_coupling"), "hot_end": cfg.get("hot_end"),
            "hot_end_target": cfg.get("hot_end_target"),
            "calibration_file": cal.get("file"), "calibration_frozen": cal.get("frozen_copy"),
            "conditions": cfg.get("conditions"), "notes": cfg.get("notes"),
            "sweep_Hz": [meta["sweep"]["start_Hz"], meta["sweep"]["stop_Hz"]],
            "f0_Hz": fit.get("f0_Hz"), "Ql": fit.get("Ql"), "Qc": fit.get("Qc"), "Qi": fit.get("Qi"),
            "coupling_branch": fit.get("coupling_branch"), "Z_port_at_f0_ohm": fit.get("Z_port_at_f0_ohm"),
        }
        _add_measurement(inst, entry, meta.get("update_measured", True))
    return dst


def record(snap, ch):
    """The whole save: data folder -> ARTIQ run -> instrument JSON. Returns a dict
    {rid, data_dir, ok, message}; never raises for a master that is down (the folder stays pending)."""
    remember_choices(ch)
    staging, stamp = write_staging(snap, ch)
    try:
        rid = submit_record(staging, stamp)
    except Exception as e:
        msg = ("ARTIQ master not reachable (%s): data kept in %s; record it later with\n"
               "    python -m edes.modules.VNA.vna_record register %s" % (e, staging, staging))
        print("!!! " + msg)
        return {"rid": None, "data_dir": staging, "ok": False, "message": msg}
    dst = finalize(staging, stamp, rid)
    msg = "RID %d -> %s" % (rid, dst)
    print(">>> VNA record " + msg)
    return {"rid": rid, "data_dir": dst, "ok": True, "message": msg}


def register(pending_dir):
    """Record a pending_<stamp> folder (master was down at save time)."""
    pending_dir = os.path.abspath(pending_dir.rstrip("/"))
    m = re.match(r"pending_(\d{8}_\d{6})$", os.path.basename(pending_dir))
    if not m:
        raise ValueError("not a pending VNA folder: %s" % pending_dir)
    rid = submit_record(pending_dir, m.group(1))
    return rid, finalize(pending_dir, m.group(1), rid)


# =============================================================================== figure
def save_figure(d, meta):
    """sparam_rid<RID>.png: |S| (dB) and phase vs frequency + S11 Smith chart; configuration in the title."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    try:
        from edes.utils.plotting import big_plt_font
        big_plt_font()
    except Exception:
        pass
    z = np.load(os.path.join(d, "sparam.npz"))
    f, s11, s21 = z["freq"] / 1e6, z["s11"], z["s21"]
    params = meta["configuration"].get("params_measured") or ["S11"]
    fig = Figure(figsize=(14, 7.5))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1])
    am, ap, asm = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    for i, (name, s) in enumerate((("S11", s11), ("S21", s21))):
        if name in params:
            am.plot(f, 20 * np.log10(np.maximum(np.abs(s), 1e-12)), color="C%d" % i, lw=1.2, label=name)
            ap.plot(f, np.degrees(np.unwrap(np.angle(s))), color="C%d" % i, lw=1.2, label=name)
    am.set_ylabel("|S| (dB)")
    am.legend(loc="lower right", fontsize=11)
    ap.set_ylabel("arg(S) (deg)")
    ap.set_xlabel("Frequency (MHz)")
    for a in (am, ap):
        a.grid(True)
    from edes.modules.VNA.live_sparam import draw_smith_grid
    draw_smith_grid(asm)
    asm.plot(s11.real, s11.imag, color="C0", lw=1.2, zorder=3)
    asm.set_title("S11, Smith chart", fontsize=12)
    cfg, fit, sw = meta["configuration"], meta.get("fit") or {}, meta["sweep"]
    hot = cfg.get("hot_end") or ""
    if cfg.get("hot_end_target"):
        hot += " (%s)" % os.path.basename(str(cfg["hot_end_target"]))
    fq = ""
    if fit.get("f0_Hz"):
        fq = "   f0 = %.4f MHz, Ql = %s, Qi = %s" % (fit["f0_Hz"] / 1e6, _fmt(fit.get("Ql")), _fmt(fit.get("Qi")))
    fig.suptitle("RID %s  %s: port %s, hot end %s%s\nswept %.3f-%.3f MHz, %d pts, avg %s; cal %s; %s"
                 % (meta.get("rid"), meta["instrument"]["name"] or "?", cfg.get("port_coupling"), hot, fq,
                    sw["start_Hz"] / 1e6, sw["stop_Hz"] / 1e6, sw["points"], sw.get("averages"),
                    os.path.basename(meta["calibration"]["file"] or "none"), cfg.get("conditions") or ""),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    name = "sparam_rid%s.png" % meta.get("rid")
    fig.savefig(os.path.join(d, name), dpi=110)
    return name


def _fmt(q):
    return "n/a" if q is None else ("%.3g" % q)


# =============================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="VNA records: instruments and pending saves")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="record a pending_<stamp> folder as an ARTIQ run")
    r.add_argument("dir")
    n = sub.add_parser("new", help="create setup_configs/components/<name>.json")
    n.add_argument("name")
    n.add_argument("--kind", default="helical_resonator", choices=KINDS)
    n.add_argument("--description", default="")
    sub.add_parser("list", help="instruments in setup_configs/components")
    a = ap.parse_args(argv)
    if a.cmd == "register":
        rid, d = register(a.dir)
        print("RID %d -> %s" % (rid, d))
    elif a.cmd == "new":
        print(new_component(a.name, a.kind, a.description))
    elif a.cmd == "list":
        for name, p, kind in list_components():
            d = read_json(p, {}) or {}
            print("%-32s %-18s %3d measurements  %s" % (name, kind, len(d.get("measurements") or []), p))


if __name__ == "__main__":
    main()
