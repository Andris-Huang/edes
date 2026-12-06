"""ft browser: click through the events of RFSoC DDR4 runs and view the standard frequency-time
analysis (:func:`rfsoc_spectrum.ft_v2` = ft_v1 + the out-of-band excitation and a real-signal
test; ft_v1 = ft_v0 + the spectrum of a chosen time window) with adjustable parameters in a web
page.

    python -m edes.experiments.analysis.ft_browser 12403-12435 [--labels labels.json]
                                                  [--port 8765] [--no-prewarm] [--open]
    python -m edes.experiments.analysis.ft_browser 12443-12499,12502- --labels labels.json   # follow

* left, grouped by DAY (expanders; their open / closed state is remembered). Filter box: type a
  parameter name (suggestions with the values present: every scalar ARTIQ argument such as Ex,
  U2, FET_V_fixed, rfsoc_pulse_voltage, the aliases ring / tip_V / valon, drive = the drive
  config's file name, date, label, setup; per event n, amp, and the ft_v2 numbers verdict, snr,
  oob_ratio, leak, d_oob, d_in ...), an operator ``= != < <= > >= ~`` (contains) ``!~``, a value
  (``|`` = or: ``U2=-0.4|-0.6``); clauses separated by ``,`` (all must hold); a bare word searches
  RID / label / date / drive. The ft_v2 numbers are those of the default-parameter result (the
  prewarm); events not judged yet are left out of a filter on them (counted). Sort by RID / time
  or any parameter, up / down. Chips: green bar = "signal", orange = "broadband".
* "setup" next to each RID: pops up the setup schematic of that RID with its README and the
  run's main settings, from the setup "database" ``setup_configs/INDEX.md`` (RID range -> folder
  with ``schematic_*.png``; ``--setup-root``); greyed when no entry covers the RID
* signal test row (ft_v2): detection window (trigger condition = the persist_us before the trigger
  / time zoom / start-end), baseline window (auto = pre-trigger part), SNR min, out-of-band
  tolerance, guard; figure 4 = in-band and out-of-band power relative to the baseline
* new runs / events: every page reload (and the "↻ runs" button) re-reads the runs whose RFSoC
  data changed since the last look (a run still recording gets its new events) and, with an
  open-ended range (``12502-``) or ``--follow`` (= every RID after the last given one), adds
  the RIDs that appeared in the RFSoC data folder since. New events are outlined green and
  their default plot is queued in the background (prewarm; not for runs that only sit on the
  backup drive, C.RFSOC_DATA_BACKUP: those are computed when clicked). The labels file is
  re-read when it changes, so labels can be added while the server runs. No restart needed.

* left: every run of the RID range that has DDR4 captures (RIDs without RFSoC data are skipped),
  its usable events (empty captures are dropped, as ft_v0/ft_v1 do); click an event to show it,
  click a RID to overlay all its events, tick several of one run + "Plot selected" to overlay them.
  "Select all (run all)" ticks every event and computes each one with the current settings;
  "All off" unticks everything and cancels what is still queued. A dot = computed with the
  current settings (shown instantly).
* top: every ft_v1 parameter. Time zoom = peak +- width/2 (peak from the running mean over the
  width, or the highest point) or a given start/end. Spectrum window (3rd figure, amber in the
  time panels) = tracks the time zoom, a given start/end, or off. Easiest: DRAG across a time
  panel (full record or zoom) of the shown figure = that event's own spectrum window, drawn
  dashed until "Apply" (set several events, then apply once); double-click a panel = back to
  the window setting. Each event's pieces are kept in memory (ft_v1 ``memo=True``), so a redraw
  only recomputes what changed (~1 s for an overlay, instead of ~8 s per event). "per event" gives some events
  their own window (``12405:1=9,11; 12405:4=20,25``; a bare ``1=9,11`` = event 1 of every run;
  ``=zoom`` / ``=off`` also work): type start/end, show the event, "set for shown event"; "clear
  shown" removes it. Other events keep the window setting and their cached results. "Apply"
  re-runs the selection.
* right: ft_v1's three figures (whole-record spectrum; in-band power vs time; spectrum of the
  window) and its printed summary
* background (noise) reference: RID(s) (``12400`` / ``12400,12402`` / ``12400:1,2;12402:3``) or
  ``self`` (the shown captures), which events of it, and which time window of each capture
  (e.g. ``self`` + ``0,9`` ms = the pre-trigger part). "use shown event" copies the shown run,
  event and spectrum window into it. The reference stays fixed while you browse, so every run
  is compared against the same noise floor. Ticked events of several runs overlay too.
* records with a pre-trigger part (DDR4 ring, e.g. 10 ms before the trigger for RIDs
  12405-12435) get a red dashed line at the trigger, and the "programmed" drive spans start
  there (:func:`sa_rfsoc_corr.trigger_time_s`, read from each capture; 0 for older data)
* below the ft figures, one drive figure per shown run (:func:`rfsoc_spectrum.drive_info`):
  programmed amplitude / carrier of every burst on the capture axis, trigger, TTL switch spans,
  all drive settings, and measured from the shown event: the drive crosstalk envelope, the line
  frequency and level per burst, level vs programmed amplitude. Computed once per run and event
  (a few s), cached; "drive figure" in the bar switches it off
* keys: j / k or arrow down / up = next / previous event
* "Save PNGs" copies the shown figures + parameters to ``/home/electron/data/ft_browser_MMDDYYYY/``

ft_v2 is called (ft_v0 and ft_v1 stay as they were). Every result is cached on disk (``--cache``, default
``/home/electron/data/ft_browser_cache``) by analysis version, run, events and parameters, so a
setting seen once comes back instantly, also after a restart. With prewarm on (default), the
default-parameter plot of every event is computed in the background (about 8 s per event); clicks
jump the queue, then "run all" batches, then the prewarm.
``--labels`` is a JSON {"<rid>": "short text"} shown next to each RID. Listens on 127.0.0.1 only.
"""
import argparse
import contextlib
import hashlib
import heapq
import io
import itertools
import json
import os
import shutil
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

from edes.experiments.analysis import rfsoc_spectrum as S      # noqa: E402
from edes.experiments.analysis import sa_rfsoc_corr as C       # noqa: E402

C.RUN_DB_AUTO_UPDATE = False   # never write the run index on a lookup; the "⟳ index" button updates it

VERSION = "ft_v2"
DEFAULTS = {"band_lo": 170.0, "band_hi": 180.0, "noise": "", "lo_mhz": "", "sideband": -1,
            "rbw_khz": 10.0, "window": "hann", "tlim": "", "time_unit": "ms", "decimation": 3000,
            "zoom_mode": "peak", "zoom_peak": "mean", "zoom_start": "", "zoom_end": "",
            "zoom_width": 2.0, "fft_mode": "zoom", "fft_start": "", "fft_end": "", "zoom_decimation": 100, "zoom_span_mhz": "",
            "power_unit": "nW", "db": False, "show_drive": "measured", "drive_mhz": "",
            "lw": 1.0, "dpi": 90, "noise_events": "", "noise_t": "", "fft_t_events": "",
            "det_mode": "trigger", "det_start": "", "det_end": "", "base_t": "",
            "snr_min": 1.3, "oob_tol_pct": 5.0, "oob_guard_mhz": 5.0, "rel_bin": 0.1}
# parameters added after the first release: left out of the cache key while at their default,
# so results computed before they existed are still found
NEW_KEYS = {"noise_events": None, "noise_t": None, "fft_t_events": None}
RUN_TRIG = {}      # rid -> trigger time [s] of its first capture (0 = record starts at trigger)
RUN_BG = set()     # rids of BACKGROUND runs (is_background): their ft_v2 figures carry the BACKGROUND tag


class _ThreadStdout:
    """``sys.stdout`` that sends each thread's prints to that thread's capture buffer, if it
    has one (:func:`_capture`), else to the real stdout. ``contextlib.redirect_stdout`` swaps
    the process-wide ``sys.stdout``: with the run catalog re-scanning (page reloads) while the
    worker captures ft_v1's output, two interleaved swaps leave stdout pointing at a dead buffer
    and the server log goes silent."""

    def __init__(self, real):
        self.real, self.local = real, threading.local()

    def _t(self):
        return getattr(self.local, "buf", None) or self.real

    def write(self, s):
        return self._t().write(s)

    def flush(self):
        return self._t().flush()

    def __getattr__(self, name):
        return getattr(self.real, name)


@contextlib.contextmanager
def _capture(buf):
    """capture this thread's prints into ``buf`` (thread-safe ``redirect_stdout``)"""
    if not isinstance(sys.stdout, _ThreadStdout):
        sys.stdout = _ThreadStdout(sys.stdout)
    loc = sys.stdout.local
    prev = getattr(loc, "buf", None)
    loc.buf = buf
    try:
        yield buf
    finally:
        loc.buf = prev
WINDOWS = ("hann", "hamming", "blackman", "blackmanharris", "flattop", "boxcar")
UNITS = ("pW", "nW", "uW", "mW", "W")


# --------------------------------------------------------------------------- parameters
def _opt_float(v):
    v = str(v).strip()
    return None if v in ("", "none", "None", "auto") else float(v)


def _opt_pair(v):
    v = str(v).strip()
    if v in ("", "none", "None", "auto"):
        return None
    a, b = [float(x) for x in v.replace(";", ",").split(",")]
    if not b > a:
        raise ValueError("window %r: need t0 < t1" % v)
    return (a, b)


def _ints(v):
    return [int(x) for x in str(v).replace(";", ",").replace(" ", ",").split(",") if x.strip()]


def parse_noise(v):
    """'' -> None, 'self', '12400' -> 12400, '12400,12402' -> [12400, 12402],
    '12400:1,2;12402:3' -> [(12400, [1, 2]), (12402, [3])]"""
    v = str(v).strip()
    if v in ("", "none", "None"):
        return None
    if v.lower() == "self":
        return "self"
    if ":" in v:
        out = []
        for part in v.split(";"):
            if part.strip():
                r, e = part.split(":")
                out.append((int(r), _ints(e)))
        return out
    r = _ints(v)
    return r[0] if len(r) == 1 else r


def parse_fft_events(v):
    """per-event spectrum windows: '1=9,11; 12439:2=50,55; 5=zoom; 6=off' ->
    [[rid or None, event, [t0, t1] | 'zoom' | 'off'], ...] (None if empty). A bare event number
    applies to that event of every run, ``rid:event`` to one run only (and wins)."""
    out = []
    for part in str(v or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError("per-event window %r: use event=t0,t1 or rid:event=t0,t1" % part)
        lhs, rhs = [x.strip() for x in part.split("=", 1)]
        rid, ev = (lhs.split(":") if ":" in lhs else (None, lhs))
        rid = None if rid is None else int(rid)
        rhs_l = rhs.lower()
        if rhs_l in ("zoom", "off"):
            w = rhs_l
        else:
            w = list(_opt_pair(rhs) or ())
            if not w:
                raise ValueError("per-event window %r: give t0,t1, zoom or off" % part)
        out.append([rid, int(ev), w])
    return out or None


def for_items(items, n, kw):
    """``n`` / ``kw`` for one ft_v1 call over ``items``: only the per-event spectrum windows of
    those events are kept (so changing another event's window leaves this cache key alone) and
    passed on as ft_v1's ``fft_t_events``"""
    spec = n.get("fft_t_events")
    sel = {}
    for r, evs in items:
        for e in evs:
            hit = None
            for rr, ee, w in spec or ():
                if ee == int(e) and rr == int(r):
                    hit = w
                elif ee == int(e) and rr is None and hit is None:
                    hit = w
            if hit is not None:
                sel[(int(r), int(e))] = hit
    n2 = dict(n, fft_t_events=[[r, e, sel[(r, e)]] for r, e in sorted(sel)] or None)
    kw2 = dict(kw)
    if sel:
        kw2["fft_t_events"] = {k: (None if w == "off" else w if w == "zoom" else tuple(w))
                               for k, w in sel.items()}
    return n2, kw2


def _win(mode, a, b, what):
    if mode != "manual":
        return None
    a, b = _opt_float(a), _opt_float(b)
    if a is None or b is None or not b > a:
        raise ValueError("%s window: give start < end" % what)
    return (a, b)


def clean_params(p):
    """the page's parameter dict -> a normalised dict (for the cache key) and ft_v0 kwargs"""
    q = dict(DEFAULTS)
    q.update({k: v for k, v in (p or {}).items() if k in DEFAULTS})
    n = {"band_lo": float(q["band_lo"]), "band_hi": float(q["band_hi"]),
         "noise": parse_noise(q["noise"]),
         "noise_events": _ints(q["noise_events"]) or None,
         "noise_t": _opt_pair(q["noise_t"]),
         "fft_t_events": parse_fft_events(q["fft_t_events"]),
         "lo_mhz": _opt_float(q["lo_mhz"]), "sideband": -1 if int(q["sideband"]) < 0 else 1,
         "rbw_khz": float(q["rbw_khz"]), "window": str(q["window"]),
         "tlim": _opt_pair(q["tlim"]), "time_unit": str(q["time_unit"]),
         "decimation": max(1, int(q["decimation"])),
         "zoom_t": _win(q["zoom_mode"], q["zoom_start"], q["zoom_end"], "zoom"),
         "zoom_peak": str(q["zoom_peak"]),
         "fft_t": ("zoom" if q["fft_mode"] == "zoom" else None if q["fft_mode"] == "off"
                   else _win("manual", q["fft_start"], q["fft_end"], "spectrum")),
         "zoom_width": float(q["zoom_width"]), "zoom_decimation": max(1, int(q["zoom_decimation"])),
         "zoom_span_mhz": _opt_float(q["zoom_span_mhz"]), "power_unit": str(q["power_unit"]),
         "db": str(q["db"]).lower() in ("1", "true", "on", "yes"),
         "show_drive": str(q["show_drive"]), "drive_mhz": _opt_float(q["drive_mhz"]),
         "lw": float(q["lw"]), "dpi": min(200, max(40, int(q["dpi"]))),
         "det_t": (str(q["det_mode"]) if q["det_mode"] in ("trigger", "zoom")
                   else _win("manual", q["det_start"], q["det_end"], "detection")),
         "base_t": _opt_pair(q["base_t"]), "snr_min": float(q["snr_min"]),
         "oob_tol": float(q["oob_tol_pct"]) / 100.0, "oob_guard_mhz": float(q["oob_guard_mhz"]),
         "rel_bin": float(q["rel_bin"])}
    if not n["band_hi"] > n["band_lo"]:
        raise ValueError("band: need low < high")
    if n["window"] not in WINDOWS:
        raise ValueError("window %r" % n["window"])
    if n["time_unit"] not in ("us", "ms", "s"):
        raise ValueError("time_unit %r" % n["time_unit"])
    if n["power_unit"] not in UNITS:
        raise ValueError("power_unit %r" % n["power_unit"])
    if n["zoom_peak"] not in ("mean", "max"):
        raise ValueError("zoom_peak %r" % n["zoom_peak"])
    if n["show_drive"] not in ("measured", "programmed", "off"):
        raise ValueError("show_drive %r" % n["show_drive"])
    if n["rbw_khz"] <= 0:
        raise ValueError("rbw_khz must be > 0")
    if not n["snr_min"] > 0 or n["oob_tol"] < 0 or n["oob_guard_mhz"] < 0 or not n["rel_bin"] > 0:
        raise ValueError("signal test: SNR min > 0, OOB tolerance >= 0, guard >= 0, bin > 0")
    if n["base_t"] is not None and not n["base_t"][1] > n["base_t"][0]:
        raise ValueError("baseline window: need t0 < t1")
    if n["noise"] is None and (n["noise_events"] or n["noise_t"]):
        raise ValueError("background events / window given but no background RID (or 'self')")
    kw = dict(band_mhz=(n["band_lo"], n["band_hi"]), noise=n["noise"],
              noise_events=n["noise_events"], noise_t=n["noise_t"], lo_mhz=n["lo_mhz"],
              sideband=n["sideband"], rbw_khz=n["rbw_khz"], window=n["window"], tlim=n["tlim"],
              time_unit=n["time_unit"], decimation=n["decimation"], zoom_t=n["zoom_t"],
              zoom_width=n["zoom_width"], zoom_peak=n["zoom_peak"], fft_t=n["fft_t"],
              zoom_decimation=n["zoom_decimation"],
              zoom_span_mhz=n["zoom_span_mhz"], power_unit=n["power_unit"], db=n["db"],
              show_drive={"measured": True, "programmed": "programmed", "off": False}[n["show_drive"]],
              drive_mhz=n["drive_mhz"], lw=n["lw"],
              det_t=n["det_t"], base_t=n["base_t"], snr_min=n["snr_min"], oob_tol=n["oob_tol"],
              oob_guard_mhz=n["oob_guard_mhz"], rel_bin=n["rel_bin"])
    return n, kw


DRIVE_VERSION = "drive_v1"
FIG_STYLE = "cap4"   # figure text style (2026-11-24: (unit), caption below <= 3 lines, Title Case labels, all figures one size)


def drive_key(rid, event, dpi):
    s = json.dumps([DRIVE_VERSION, int(rid), None if event is None else int(event), int(dpi)])
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def norm_items(items):
    """[[rid, [events]], ...] -> sorted, merged per RID"""
    by = {}
    for r, evs in items:
        by.setdefault(int(r), set()).update(int(e) for e in evs)
    return [[r, sorted(by[r])] for r in sorted(by)]


def job_key(items, n):
    """cache key of one ft_v1 call over ``items`` = [[rid, [events]], ...]; a single run keeps the
    original key format, new parameters only enter when not at their default, and a run with a
    pre-trigger part is salted (its figures gained the trigger line / shifted drive spans)"""
    items = norm_items(items)
    nk = {k: v for k, v in n.items() if not (k in NEW_KEYS and v == NEW_KEYS[k])}
    head = [int(items[0][0]), items[0][1]] if len(items) == 1 else [items]
    s = json.dumps([VERSION, *head, nk], sort_keys=True)
    if any(RUN_TRIG.get(r, 0) > 0 for r, _ in items):
        s += "|trig1"
    if any(r in RUN_BG for r, _ in items):
        s += "|bg1"                         # figures re-made with the BACKGROUND tag (2026-11-20)
    s += "|" + FIG_STYLE
    return hashlib.sha1(s.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- runs
def parse_rid_spec(specs):
    """RIDs / ranges -> (sorted RIDs, open_from): ``12403-12435,12440`` lists them; an
    open-ended range ``12502-`` means 12502 and every later RID (``open_from`` = 12502, the
    RIDs found so far are filled in by :class:`Catalog`)."""
    out, open_from = [], None
    for s in specs:
        for part in str(s).split(","):
            part = part.strip()
            if part.endswith("-"):
                a = int(part[:-1])
                open_from = a if open_from is None else min(open_from, a)
            elif "-" in part:
                a, b = part.split("-")
                out += list(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
    return sorted(set(out)), open_from


def parse_rids(specs):
    return parse_rid_spec(specs)[0]


def scan_runs(rids, labels):
    runs = []
    for rid in rids:
        try:
            with _capture(io.StringIO()):
                run = C.load_run(rid)
                man = (run.get("rfsoc") or {}).get("manifest")
                if man is None or not (run.get("rfsoc") or {}).get("fetch_dir"):
                    continue
                usable = C._select_events(run)
        except Exception:
            continue                                   # no RFSoC data (e.g. a tip sweep)
        ok = [m for m in man if m.get("capture") == "ok"]
        RUN_TRIG[rid] = C.trigger_time_s(run)
        good = {C._event_number(m["npz"]) for m in usable}
        evs = []
        for m in ok:
            k = C._event_number(m.get("npz"))
            ring = m.get("ring") if isinstance(m.get("ring"), dict) else {}
            evs.append({"n": k, "usable": k in good, "iso": m.get("iso", ""),
                        "amp": m.get("amp"), "gap_s": m.get("iter_gap_s"),
                        "n_gaps": ring.get("n_gaps"), "gap_samples": ring.get("gap_samples"),
                        "n_samples": m.get("n_samples")})
        cls = os.path.basename(run.get("h5", "")).split("-", 1)[-1].replace(".h5", "")
        try:
            st = time.localtime(float(run.get("artiq_start_time")))
            date, start = time.strftime("%Y-%m-%d", st), time.strftime("%Y-%m-%d %H:%M", st)
        except (TypeError, ValueError):
            date, start = "unknown date", ""
        fd = run["rfsoc"]["fetch_dir"]
        on_backup = (os.path.dirname(os.path.realpath(fd.rstrip("/")))
                     != os.path.realpath(C.RFSOC_DATA_ROOT))
        prm = run_params(run, rid, cls, date)
        prm["stored"] = "backup" if on_backup else "PC"
        runs.append({"rid": rid, "label": labels.get(str(rid), ""), "cls": cls,
                     "start": start, "date": date,
                     "n_saved": len(ok), "n_usable": len(good), "events": evs,
                     "t_trig_ms": round(RUN_TRIG[rid] * 1e3, 3),
                     "fetch_dir": fd, "on_backup": on_backup, "params": prm})
    return runs


# short names for the run parameters people filter on most (the ARTIQ argument they stand for)
PARAM_ALIASES = {"ring": "FET_V_fixed", "tip_trap_V": "FET_V_nominal", "valon": "P_load"}


def run_params(run, rid, cls, date):
    """the filterable parameters of a run: every scalar ARTIQ argument (Ex, U2, FET_V_fixed,
    P_load, rfsoc_pulse_voltage, ...), plus rid, date, class, ``drive`` (the drive config's
    file name), the aliases of :data:`PARAM_ALIASES` and the trigger time. ``kind`` = "background" /
    "trap" (``bg`` true/false) and ``tip_V`` / ``tip_off_V`` = the tip levels APPLIED (a background run
    holds the tip at the trap OFF level: tip_V 550, not FET_V_nominal 850; ``tip_trap_V`` = FET_V_nominal)"""
    a = run.get("args") or {}
    p = {k: v for k, v in a.items() if isinstance(v, (bool, int, float, str)) and v != ""}
    for k, v in PARAM_ALIASES.items():
        if v in a:
            p[k] = a[v]
    cfg = a.get("rfsoc_pulse_config")
    if isinstance(cfg, str) and cfg:
        p["drive"] = os.path.basename(cfg.rstrip("/")).replace(".json", "")
    p.update(rid=rid, date=date, cls=cls, t_trig_ms=round(RUN_TRIG.get(rid, 0) * 1e3, 3))
    try:
        k = C.run_kind(run)
        p.update(kind=k["kind"], bg=k["background"])
        (RUN_BG.add if k["background"] else RUN_BG.discard)(int(rid))
        if k["tip_on_V"] is not None:
            p["tip_V"] = k["tip_on_V"]
        if k["tip_off_V"] is not None:
            p["tip_off_V"] = k["tip_off_V"]
    except Exception:                       # never let the tag break the run list
        pass
    return p


# --------------------------------------------------------------------------- timing diagram
_TIMING_LOCK = threading.Lock()


def timing_png(cache, rid):
    """the programmed timing of RID ``rid`` (timing_diagram.py: detection, tip, trap RF, drive if any) as a PNG
    in the figure cache; redrawn when the run's .h5 is newer than the cached file"""
    from edes.experiments.analysis import timing_diagram as TD
    d = os.path.join(cache, "timing")
    fn = os.path.join(d, "timing_rid%d.png" % rid)
    h5 = (C.load_run(rid) or {}).get("h5")
    if os.path.exists(fn) and not (h5 and os.path.exists(h5) and os.path.getmtime(h5) > os.path.getmtime(fn)):
        return fn
    with _TIMING_LOCK:                   # pyplot is not thread safe
        out = TD.timing_diagram(rid, save=d, dpi=90)
        plt.close(out["fig"])
    return out["saved"]


# --------------------------------------------------------------------------- setup configs
SETUP_ROOT = "/home/electron/artiq/experiment/artiq-master/repository/setup_configs"


def setup_index(root=None):
    """``<root>/INDEX.md`` (the setup "database": a table | date | RIDs | folder | notes |, RIDs
    as ``12500 - 12533`` or ``12534 - (open)``, folder as `` `20261118/` (schematic_20261118a)``)
    -> [{"date", "rid0", "rid1" (None = open), "folder", "schematic" (path in root or None),
    "readme", "notes"}]"""
    import re
    root = root or SETUP_ROOT
    try:
        lines = open(os.path.join(root, "INDEX.md"), encoding="utf-8").read().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 3 or not ln.strip().startswith("|"):
            continue
        m = re.match(r"^(\d+)\s*(?:-|–|to)\s*(\d+|\(?open\)?)?\s*$", c[1]) or \
            re.match(r"^(\d+)()$", c[1])
        if not m:
            continue
        folder = re.search(r"`([^`]+)`", c[2])
        folder = (folder.group(1) if folder else c[2]).strip().strip("/")
        sch = re.search(r"\((schematic[^)\s]*)\)", c[2])
        sch_path = None
        if sch:
            nm = sch.group(1)
            sch_path = "%s/%s%s" % (folder, nm, "" if nm.endswith(".png") else ".png")
        else:
            try:
                pngs = sorted(f for f in os.listdir(os.path.join(root, folder))
                              if f.startswith("schematic") and f.endswith(".png"))
                sch_path = "%s/%s" % (folder, pngs[-1]) if pngs else None
            except OSError:
                pass
        if sch_path and not os.path.exists(os.path.join(root, sch_path)):
            sch_path = None
        readme = "%s/README.md" % folder
        out.append({"date": c[0], "rid0": int(m.group(1)),
                    "rid1": int(m.group(2)) if m.group(2) and m.group(2).isdigit() else
                    (None if m.group(2) else int(m.group(1))),
                    "folder": folder, "schematic": sch_path,
                    "readme": readme if os.path.exists(os.path.join(root, readme)) else None,
                    "notes": c[3] if len(c) > 3 else ""})
    return out


def setup_for(rid, index):
    """the INDEX.md entry whose RID range holds ``rid`` (the last one if several), or None"""
    hit = [e for e in index if e["rid0"] <= rid and (e["rid1"] is None or rid <= e["rid1"])]
    return hit[-1] if hit else None


class Catalog:
    """the runs shown in the page, kept up to date: :meth:`refresh` (every page load and the
    "↻ runs" button) re-reads only the runs whose RFSoC data changed (``manifest.jsonl`` /
    ``status.json`` of their ``artiq_<rid>_*`` folders), retries runs whose data exists but
    could not be read yet (still running), adds RIDs >= ``open_from`` that appeared in
    ``RFSOC_DATA_ROOT`` (follow mode), reloads the labels file when it changed, and queues the
    default plot of every new usable event (prewarm)."""

    def __init__(self, rids, open_from=None, labels_path="", worker=None, prewarm=True,
                 setup_root=None):
        self.rids, self.open_from = set(rids), open_from
        self.setup_root, self.mcache = setup_root, {}
        self.labels_path, self.labels, self._lab_sig = labels_path, {}, None
        self.worker, self.prewarm = worker, prewarm
        self.sig, self.data, self.runs = {}, {}, []
        self.lock = threading.Lock()

    def _load_labels(self):
        if not self.labels_path:
            return
        try:
            st = os.stat(self.labels_path)
            sig = (st.st_mtime_ns, st.st_size)
            if sig != self._lab_sig:
                self.labels, self._lab_sig = json.load(open(self.labels_path)), sig
        except (OSError, ValueError) as e:
            print("[catalog] labels %s: %s" % (self.labels_path, e), flush=True)

    @staticmethod
    def _dirs():
        """{rid: [session folder paths]} over every RFSoC data root (C.rfsoc_data_roots: the
        default folder, then the backup drive; a session can be in both, C.load_run picks
        the complete copy)"""
        out = {}
        for root in C.rfsoc_data_roots():
            try:
                names = os.listdir(root)
            except OSError:
                continue
            for nm in names:
                p = nm.split("_")
                if len(p) >= 2 and p[0] == "artiq" and p[1].isdigit():
                    out.setdefault(int(p[1]), []).append(os.path.join(root, nm))
        return out

    @staticmethod
    def _sig(rid, dirs):
        s = []
        for nm in sorted(dirs.get(rid, [])):
            for f in ("manifest.jsonl", "status.json"):
                try:
                    st = os.stat(os.path.join(nm, f))
                    s.append((nm, f, st.st_mtime_ns, st.st_size))
                except OSError:
                    s.append((nm, f, None, None))
            # a capture's .npz can land after its manifest line (live fetch, a copy back from
            # the backup drive): count them and their total size
            sz = C._npz_sizes(nm)
            s.append((nm, "npz", len(sz), sum(sz.values())))
        return tuple(s)

    def _metrics(self, rid, n, n0):
        """an event's ft_v2 numbers from its default-parameter result (the prewarm), or None
        while that is not computed yet"""
        if self.worker is None:
            return None
        key = job_key([[rid, [n]]], for_items([[rid, [n]]], n0, {})[0])
        if key in self.mcache:
            return self.mcache[key]
        info = self.worker.done_info(key)
        if info is None:
            return None
        pe = (info.get("per_event") or [{}])[0]
        o = pe.get("oob") or {}
        m = {"verdict": o.get("verdict"), "snr": o.get("snr"), "oob_ratio": o.get("oob_ratio"),
             "leak": o.get("leak"), "d_oob": o.get("d_oob"), "d_in": o.get("d_in"),
             "p_oob_base": o.get("p_oob_base"), "p_in_base": o.get("p_in_base"),
             "in_mean": pe.get("mean"), "in_max": pe.get("max"), "peak_t": pe.get("peak_t")}
        self.mcache[key] = m
        return m

    def refresh(self):
        """re-scan what changed; returns (runs, [(rid, event), ...] new usable events)"""
        with self.lock:
            self._load_labels()
            dirs = self._dirs()
            rids = set(self.rids)
            if self.open_from is not None:
                rids |= {r for r in dirs if r >= self.open_from}
            new = []
            for rid in sorted(rids):
                sig = self._sig(rid, dirs)
                old = self.data.get(rid)
                if rid in self.data and self.sig.get(rid) == sig and (old is not None or not sig):
                    continue                     # unchanged (or no RFSoC data at all, e.g. a tip sweep)
                r = scan_runs([rid], {})
                self.data[rid], self.sig[rid] = (r[0] if r else None), sig
                if r:
                    seen = {e["n"] for e in old["events"] if e["usable"]} if old else set()
                    new += [(rid, e["n"]) for e in r[0]["events"]
                            if e["usable"] and e["n"] not in seen]
            ix = setup_index(self.setup_root)
            n0, _ = clean_params({})
            out = []
            for r in sorted(rids):
                d = self.data.get(r)
                if not d:
                    continue
                lab = self.labels.get(str(r), "")
                se = setup_for(r, ix)
                out.append(dict(d, label=lab, setup=se, params=dict(
                    d["params"], label=lab, setup=se["date"] if se else ""),
                    events=[dict(e, m=self._metrics(r, e["n"], n0)) if e["usable"] else e
                            for e in d["events"]]))
            self.runs = out
            runs = self.runs
        # no prewarm for runs read from the backup drive (computed when clicked)
        backup = {r for r, d in self.data.items() if d and d.get("on_backup")}
        if new and self.prewarm and self.worker is not None:
            w = self.worker
            for rid, n in new:
                if rid in backup:
                    continue
                k = w.submit([[rid, [n]]], {}, prio=1)
                with w.cv:
                    if k not in w.prewarm_keys:
                        w.prewarm_keys.add(k)
                        w.prewarm_total = len(w.prewarm_keys)
                        if w.done_info(k) is not None:
                            w.prewarm_done += 1
        return runs, new


# --------------------------------------------------------------------------- worker
class Worker:
    """one thread runs ft_v0 (memory: ~1-2 GB per event while it runs); a priority queue,
    clicks (0) before the background prewarm (1)"""

    def __init__(self, cache):
        self.cache = cache
        self.q, self.cnt = [], itertools.count()
        self.cv = threading.Condition()
        self.state = {}            # key -> {"status", "msg", "t0", ...}
        self.prewarm_total = self.prewarm_done = 0
        self.prewarm_keys = set()
        self.batch_keys = set()
        self.current = None
        threading.Thread(target=self._loop, daemon=True).start()

    def files(self, key):
        b = os.path.join(self.cache, key)
        return (b + "_freq.png", b + "_time.png", b + "_info.json", b + "_win.png",
                b + "_drive.png", b + "_oob.png")

    def done_info(self, key):
        """the cached result of ``key``, or None; results from before the draggable time figure
        (no ``time_axes``) count as missing and are recomputed once"""
        i = self.files(key)[2]
        if not os.path.exists(i):
            return None
        try:
            info = json.load(open(i))
        except (OSError, ValueError):
            return None
        return info if "time_axes" in info else None

    def lookup(self, key):
        info = self.done_info(key)
        if info is not None:
            return {"status": info.get("status", "done"), **info}
        with self.cv:
            st = self.state.get(key)
            if st is None:
                return None
            pos = None
            if st["status"] == "queued":
                pend = sorted(self.q)
                pos = 1 + next((j for j, x in enumerate(pend) if x[2] == key), 0)
            return {**st, "queue_pos": pos}

    def submit(self, items, params, prio=0):
        n, kw = clean_params(params)
        items = norm_items(items)
        n, kw = for_items(items, n, kw)
        key = job_key(items, n)
        if self.done_info(key) is not None:
            return key
        with self.cv:
            st = self.state.get(key)
            if st and st["status"] in ("queued", "running"):
                if st["status"] == "queued":                     # promote (click > batch > prewarm)
                    self.q = [(min(prio, x[0]) if x[2] == key else x[0], x[1], x[2], x[3])
                              for x in self.q]
                    heapq.heapify(self.q)
                return key
            self.state[key] = {"status": "queued", "items": items,
                               "params": n, "t_submit": time.time()}
            heapq.heappush(self.q, (prio, next(self.cnt), key, ("ft", items, n, kw)))
            self.cv.notify()
        return key

    def submit_drive(self, rid, event, dpi=90, prio=0.2):
        """the drive figure of one run, measured on ``event``"""
        rid, dpi = int(rid), min(200, max(40, int(dpi)))
        event = None if event is None else int(event)
        key = drive_key(rid, event, dpi)
        if os.path.exists(self.files(key)[2]):
            return key
        with self.cv:
            st = self.state.get(key)
            if st and st["status"] in ("queued", "running"):
                return key
            self.state[key] = {"status": "queued", "kind": "drive", "rid": rid, "event": event,
                               "t_submit": time.time()}
            heapq.heappush(self.q, (prio, next(self.cnt), key, ("drive", rid, event, dpi)))
            self.cv.notify()
        return key

    def cancel_batch(self):
        """drop the queued (not yet running) jobs of the current batch"""
        with self.cv:
            drop = {k for k in self.batch_keys - self.prewarm_keys
                    if self.state.get(k, {}).get("status") == "queued"}
            self.q = [x for x in self.q if x[2] not in drop]
            heapq.heapify(self.q)
            for k in drop:
                self.state.pop(k, None)
            self.batch_keys = set()
            return len(drop)

    def _loop(self):
        while True:
            with self.cv:
                while not self.q:
                    self.cv.wait()
                prio, _, key, job = heapq.heappop(self.q)
                self.state[key].update(status="running", t0=time.time())
                self.current = key
            if job[0] == "drive":
                self._run_drive(key, *job[1:])
            else:
                self._run(key, *job[1:])
            with self.cv:
                self.current = None
                if key in self.prewarm_keys:
                    self.prewarm_done += 1

    def _run_drive(self, key, rid, event, dpi):
        i_json, d_png = self.files(key)[2], self.files(key)[4]
        buf = io.StringIO()
        t0 = time.time()
        try:
            with _capture(buf):
                out = S.drive_info(rid, event=event)
            out["fig"].savefig(d_png, dpi=dpi)
            info = {"status": "done", "kind": "drive", "rid": rid, "event": out["event"],
                    "trigger_ms": out["trigger_ms"], "edges_ms": out["edges_ms"][:50],
                    "switch": out["switch"], "settings": out["settings"],
                    "bursts": out["bursts"], "seconds": time.time() - t0}
        except Exception as e:
            info = {"status": "error", "kind": "drive", "rid": rid, "event": event,
                    "error": "%s: %s" % (type(e).__name__, e),
                    "log": (buf.getvalue() + "\n" + traceback.format_exc())[-4000:]}
        finally:
            plt.close("all")
        if info["status"] == "done":
            json.dump(info, open(i_json, "w"), indent=1, default=float)
        with self.cv:
            self.state[key] = info

    def _run(self, key, items, n, kw):
        f_png, t_png, i_json, w_png = self.files(key)[:4]
        buf = io.StringIO()
        t0 = time.time()
        try:
            with _capture(buf):
                if len(items) == 1:
                    out = S.ft_v2(items[0][0], events=items[0][1], quiet=False, memo=True,
                                  **kw)
                else:
                    out = S.ft_v2([tuple(x) for x in items], quiet=False, memo=True, **kw)
            if out is None:
                raise ValueError("nothing to analyse (no usable capture among %s)" % items)
            out["fig_freq"].savefig(f_png, dpi=n["dpi"])
            out["fig_time"].savefig(t_png, dpi=n["dpi"])
            # where each time panel sits in the PNG (fractions from the top left) and its time
            # range, so the page can turn a drag into a spectrum window for that event
            geo = []
            axs_t = out.get("axes_time")
            for (af, az), e in zip([] if axs_t is None else axs_t, out["events"]):
                for ax, kind in ((af, "full"), (az, "zoom")):
                    b = ax.get_position()
                    geo.append({"rid": int(e["rid"]), "event": int(e["event"]), "kind": kind,
                                "x0": float(b.x0), "x1": float(b.x1),
                                "y0": float(1 - b.y1), "y1": float(1 - b.y0),
                                "xlim": [float(v) for v in ax.get_xlim()]})
            if out.get("fig_win") is not None:
                out["fig_win"].savefig(w_png, dpi=n["dpi"])
            if out.get("fig_oob") is not None:
                out["fig_oob"].savefig(self.files(key)[5], dpi=n["dpi"])
            evs = [{"rid": e["rid"], "event": e["event"], "label": e["label"],
                    "t_trig": e.get("t_trig"),
                    "mean": float(S.np.nanmean(e["p"])), "max": float(S.np.nanmax(e["p"])),
                    "zoom_t": [float(x) for x in e["zoom_t"]],
                    "peak_t": e.get("peak_t"),
                    "fft_t": None if e.get("fft_t") is None else [float(x) for x in e["fft_t"]],
                    "rbw_win": e.get("rbw_win"), "oob": e.get("oob")} for e in out["events"]]
            bg = out.get("background")
            info = {"status": "done", "items": items, "params": n,
                    "unit": out["unit"], "rbw_hz": float(out["rbw"]), "per_event": evs,
                    "has_win": out.get("fig_win") is not None, "time_axes": geo,
                    "has_oob": out.get("fig_oob") is not None,
                    "background": None if bg is None else
                    {"label": bg["label"], "level": bg["level"], "sd": bg["sd"]},
                    "log": buf.getvalue()[-4000:], "seconds": time.time() - t0}
        except Exception as e:
            info = {"status": "error", "items": items, "params": n,
                    "error": "%s: %s" % (type(e).__name__, e),
                    "log": (buf.getvalue() + "\n" + traceback.format_exc())[-4000:]}
        finally:
            plt.close("all")
        if info["status"] == "done":
            json.dump(info, open(i_json, "w"), indent=1, default=float)
        with self.cv:
            self.state[key] = info


# --------------------------------------------------------------------------- http
def make_handler(catalog, worker, save_root):
    page = PAGE.replace("__DEFAULTS__", json.dumps(DEFAULTS)).replace(
        "__WINDOWS__", json.dumps(WINDOWS)).replace("__UNITS__", json.dumps(UNITS)).replace("__VERSION__", VERSION)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, default=str)
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if u.path == "/api/runs":
                runs, new = catalog.refresh()
                if new:
                    print("[catalog] %d new event(s): %s" % (len(new), ", ".join(
                        "%d:%d" % x for x in new)), flush=True)
                return self._send(200, runs)
            if u.path == "/api/status":
                key = parse_qs(u.query).get("key", [""])[0]
                st = worker.lookup(key) or {"status": "unknown"}
                st.pop("log", None) if st.get("status") in ("queued", "running") else None
                return self._send(200, st)
            if u.path == "/api/progress":
                with worker.cv:
                    bk = list(worker.batch_keys)
                    berr = sum(worker.state.get(k, {}).get("status") == "error" for k in bk)
                bdone = berr + sum(os.path.exists(worker.files(k)[2]) for k in bk)
                return self._send(200, {"prewarm_done": worker.prewarm_done,
                                        "prewarm_total": worker.prewarm_total,
                                        "queued": len(worker.q), "batch_total": len(bk),
                                        "batch_done": bdone})
            if u.path.startswith("/setup/"):
                root = os.path.realpath(catalog.setup_root or SETUP_ROOT)
                fn = os.path.realpath(os.path.join(root, u.path[len("/setup/"):]))
                ext = os.path.splitext(fn)[1].lower()
                types = {".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml",
                         ".md": "text/plain; charset=utf-8", ".json": "application/json",
                         ".pdf": "application/pdf"}
                if fn.startswith(root + os.sep) and ext in types and os.path.isfile(fn):
                    return self._send(200, open(fn, "rb").read(), types[ext])
                return self._send(404, {"error": "no such setup file"})
            if u.path.startswith("/timing/"):
                try:
                    rid = int(os.path.basename(u.path).split(".")[0])
                    return self._send(200, open(timing_png(worker.cache, rid), "rb").read(), "image/png")
                except Exception as e:
                    return self._send(404, {"error": "no timing diagram: %s: %s" % (type(e).__name__, e)})
            if u.path.startswith("/png/"):
                name = os.path.basename(u.path)
                fn = os.path.join(worker.cache, name)
                if name.endswith(".png") and os.path.exists(fn):
                    return self._send(200, open(fn, "rb").read(), "image/png")
                return self._send(404, {"error": "no such figure"})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                b = self._body()
                if u.path == "/api/ft":
                    items = b.get("items") or [[b["rid"], b["events"]]]
                    key = worker.submit(items, b.get("params"))
                    return self._send(200, {"key": key, **(worker.lookup(key) or {})})
                if u.path == "/api/drive":
                    p = b.get("params") or {}
                    key = worker.submit_drive(b["rid"], b.get("event"), p.get("dpi") or DEFAULTS["dpi"])
                    return self._send(200, {"key": key, **(worker.lookup(key) or {})})
                if u.path == "/api/cached":
                    n, _ = clean_params(b.get("params"))
                    done = [[r["rid"], e["n"]] for r in catalog.runs for e in r["events"]
                            if e["usable"] and worker.done_info(
                                job_key([[r["rid"], [e["n"]]]], for_items(
                                    [[r["rid"], [e["n"]]]], n, {})[0])) is not None]
                    return self._send(200, {"done": done})
                if u.path == "/api/batch":
                    keys = [worker.submit([[r, [e]]], b.get("params"), prio=0.5)
                            for r, e in b["items"]]
                    with worker.cv:
                        worker.batch_keys = set(keys)
                    return self._send(200, {"n": len(keys)})
                if u.path == "/api/cancel":
                    return self._send(200, {"dropped": worker.cancel_batch()})
                if u.path == "/api/reindex":
                    t0 = time.time()
                    n, total = C.run_db_update()
                    print("[run_db] %d run(s) reindexed, %d in the index (%.1f s)" % (
                        n, total, time.time() - t0), flush=True)
                    return self._send(200, {"n": n, "total": total, "s": round(time.time() - t0, 1)})
                if u.path == "/api/save":
                    key = str(b["key"])
                    info = worker.lookup(key) or {}
                    if info.get("status") != "done":
                        return self._send(400, {"error": "nothing finished to save"})
                    d = os.path.join(save_root, "ft_browser_" + time.strftime("%m%d%Y"))
                    os.makedirs(d, exist_ok=True)
                    items = info.get("items") or [[info["rid"], info["events"]]]
                    tag = "_".join("rid%d_ev%s" % (r, "-".join(map(str, ev))) for r, ev in items)
                    tag = "%s_%s" % (tag, key[:6])
                    fs_ = worker.files(key)
                    f, t, i, w, o = fs_[0], fs_[1], fs_[2], fs_[3], fs_[5]
                    out = [os.path.join(d, "%s_%s_%s" % (VERSION, x, tag))
                           for x in ("freq", "time", "params", "win", "oob")]
                    out = [o_ + (".json" if "_params_" in o_ else ".png") for o_ in out]
                    pairs = [(a_, b_) for a_, b_ in zip((f, t, i, w, o), out) if os.path.exists(a_)]
                    for dk in b.get("drive_keys") or []:
                        dk = os.path.basename(str(dk))
                        di = worker.lookup(dk) or {}
                        if di.get("status") == "done":
                            pairs.append((worker.files(dk)[4], os.path.join(
                                d, "%s_rid%d_ev%s_%s.png" % (DRIVE_VERSION, di["rid"], di["event"], dk[:6]))))
                    pairs = [(a_, b_) for a_, b_ in pairs if os.path.exists(a_)]
                    for src, dst in pairs:
                        shutil.copyfile(src, dst)
                    out = [b_ for _, b_ in pairs]
                    return self._send(200, {"saved": out})
            except Exception as e:
                return self._send(400, {"error": "%s: %s" % (type(e).__name__, e)})
            self._send(404, {"error": "not found"})
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rids", nargs="+", help="RIDs / ranges, e.g. 12403-12435 or 12405,12411; "
                    "an open end (12502-) also takes every later RID")
    ap.add_argument("--labels", default="", help='JSON {"<rid>": "label"} (re-read when it changes)')
    ap.add_argument("--follow", action="store_true",
                    help="add new RIDs after the last given one on every page load "
                         "(same as an open-ended range)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cache", default="/home/electron/data/ft_browser_cache")
    ap.add_argument("--save-root", default="/home/electron/data")
    ap.add_argument("--no-prewarm", action="store_true")
    ap.add_argument("--setup-root", default=SETUP_ROOT,
                    help="setup configs (INDEX.md: RID range -> folder with the schematic)")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args(argv)
    os.makedirs(a.cache, exist_ok=True)
    if not isinstance(sys.stdout, _ThreadStdout):       # per-thread print capture (see _capture)
        sys.stdout = _ThreadStdout(sys.stdout)
    rids, open_from = parse_rid_spec(a.rids)
    if a.follow and open_from is None and rids:
        open_from = max(rids) + 1
    worker = Worker(a.cache)
    catalog = Catalog(rids, open_from, a.labels, worker, prewarm=not a.no_prewarm,
                      setup_root=a.setup_root)
    runs, _ = catalog.refresh()
    print("ft browser (%s): %d runs with DDR4 data, %d usable events%s" % (
        VERSION, len(runs), sum(r["n_usable"] for r in runs),
        "" if open_from is None else "; following new RIDs >= %d" % open_from), flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(catalog, worker, a.save_root))
    url = "http://127.0.0.1:%d/" % a.port
    print("serving on " + url, flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# --------------------------------------------------------------------------- page
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ft browser</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--fg:#1d1d1b;--mut:#6b6b66;--line:#dcdcd6;--acc:#1f5fbf;--sel:#e3ecfa;--warn:#a2400c;--amb:#e6b800}
@media (prefers-color-scheme:dark){:root{--bg:#18191b;--panel:#222326;--fg:#e8e8e4;--mut:#9a9a94;--line:#38393c;--acc:#7aa7ee;--sel:#2a3550;--warn:#e98b5a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;gap:16px;align-items:baseline;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
header h1{font-size:16px;margin:0}
#prog{color:var(--mut);font-size:13px}
main{display:grid;grid-template-columns:350px 1fr;height:calc(100vh - 45px)}
#side{overflow:auto;border-right:1px solid var(--line);background:var(--panel);padding:6px 0}
#sidebtn{display:flex;gap:6px;padding:4px 10px 8px;border-bottom:1px solid var(--line)}
.run{border-bottom:1px solid var(--line);padding:6px 10px}
.run h3{margin:0;font-size:13px;font-weight:600;cursor:pointer;display:flex;justify-content:space-between;gap:6px}
.run h3 .lab{font-weight:400;color:var(--mut)}
.bgtag{display:inline-block;margin-left:6px;padding:0 5px;border-radius:3px;font-size:11px;font-weight:600;letter-spacing:.03em;background:#7a7a7a;color:#fff;vertical-align:1px}
.run .meta{font-size:12px;color:var(--mut)}
.run .meta .trig{color:#c0392b}
.evs{display:flex;flex-wrap:wrap;gap:4px;margin-top:5px}
.ev{display:inline-flex;align-items:center;gap:3px;border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:12px;cursor:pointer;user-select:none;background:var(--bg)}
.ev.cur{background:var(--sel);border-color:var(--acc)}
.ev.new{outline:2px solid #2ca02c;outline-offset:1px}
.ev.empty{opacity:.45;cursor:default;text-decoration:line-through}
.ev.cached::after{content:"•";color:var(--acc);margin-left:2px}
.ev input{margin:0}
.ev.v-sig{border-left:4px solid #2ca02c}
.ev.v-bb{border-left:4px solid #e08a00}
.ev.v-low{border-left:4px solid var(--line)}
#fltbox{padding:6px 10px 8px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:5px}
.fltwrap{position:relative}
#flt{width:100%;font:13px system-ui;padding:4px 6px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg)}
#flt.bad{border-color:var(--warn)}
#sugg{position:absolute;z-index:20;left:0;right:0;top:100%;background:var(--panel);border:1px solid var(--line);border-radius:4px;box-shadow:0 4px 14px rgba(0,0,0,.18);max-height:300px;overflow:auto;display:none}
#sugg div{padding:3px 7px;font-size:12px;cursor:pointer;display:flex;justify-content:space-between;gap:8px}
#sugg div span{color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:60%}
#sugg div.on,#sugg div:hover{background:var(--sel)}
.fltrow{display:flex;gap:5px;align-items:center;flex-wrap:wrap}
.fltrow select{width:auto;max-width:150px}
.fltrow button{padding:2px 7px}
#flthint{font-size:11.5px}
#flthint .bad{color:var(--warn)}
details.day{border-bottom:2px solid var(--line)}
details.day>summary{padding:6px 10px;cursor:pointer;font-size:13px;background:var(--bg);position:sticky;top:0;z-index:5;list-style:none}
details.day>summary::before{content:"▸ ";color:var(--mut)}
details.day[open]>summary::before{content:"▾ "}
details.day>summary .cnt{color:var(--mut);font-weight:400}
.run h3 .sbtn{font:11px system-ui;padding:0 5px;border-radius:3px;margin-left:4px;cursor:pointer}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:100;display:flex;align-items:flex-start;justify-content:center;padding:30px 16px;overflow:auto}
.modal[hidden]{display:none}
.mbox{background:var(--panel);color:var(--fg);border-radius:8px;max-width:min(1400px,96vw);width:100%;padding:12px 16px;box-shadow:0 10px 40px rgba(0,0,0,.35)}
.mhead{display:flex;gap:12px;align-items:baseline;margin-bottom:8px}
.mhead .sp{flex:1}
.mbox img{max-width:100%;background:#fff;border:1px solid var(--line);cursor:zoom-in}
.mbox img.full{max-width:none;cursor:zoom-out}
.mbox pre{white-space:pre-wrap;font:12px ui-monospace,monospace;background:var(--bg);padding:8px;border-radius:4px;max-height:50vh;overflow:auto}
.mbox table{border-collapse:collapse;font-size:12px;margin:6px 0}
.mbox td{padding:1px 10px 1px 0}
.mbox td:first-child{color:var(--mut)}
#right{overflow:auto;padding:10px 16px 40px}
form{display:flex;flex-direction:column;gap:6px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px}
.row{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:flex-end}
.row b{font-size:12px;width:78px;color:var(--fg);align-self:center}
label{display:flex;flex-direction:column;font-size:11px;color:var(--mut)}
input.wide{width:150px}
input[type=text],input[type=number],select{font:13px system-ui;width:92px;padding:3px 5px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg)}
input:disabled{opacity:.4}
select.wide{width:130px}
label.cb{flex-direction:row;align-items:center;gap:4px;font-size:13px;color:var(--fg)}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;background:var(--amb);opacity:.7;vertical-align:-1px}
button{font:13px system-ui;padding:5px 11px;border-radius:4px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
button.pri{background:var(--acc);color:#fff;border-color:var(--acc)}
button.pri.need{box-shadow:0 0 0 3px #e08a00}
.pend{position:absolute;pointer-events:none;border:2px dashed #e08a00;background:rgba(255,165,0,.12);box-sizing:border-box}
#bar{display:flex;gap:10px;align-items:center;margin:10px 0;flex-wrap:wrap}
#msg{color:var(--mut)}
#msg.err{color:var(--warn)}
#figs img,#drive img{max-width:100%;display:block;margin:0 0 10px;background:#fff;border:1px solid var(--line)}
.tw{position:relative;display:inline-block;max-width:100%}
.tw img{cursor:crosshair;user-select:none;-webkit-user-drag:none}
.selbox{position:absolute;display:none;pointer-events:none;background:rgba(255,165,0,.30);border-left:2px solid #e08a00;border-right:2px solid #e08a00}
.seltip{position:absolute;display:none;pointer-events:none;background:#222;color:#fff;font:12px monospace;padding:2px 5px;border-radius:3px;white-space:nowrap}
#drive .hint.err{color:var(--warn)}
#sum{font:12px ui-monospace,monospace;white-space:pre-wrap;color:var(--mut);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px}
.hint{font-size:12px;color:var(--mut)}
@media (max-width:800px){main{grid-template-columns:1fr;height:auto}#side{max-height:40vh}}
</style></head><body>
<header><h1>ft browser · __VERSION__</h1><span id="prog"></span><span class="hint">click an event · j/k next/prev · tick events (any runs) + "Plot selected" to overlay · • = computed with the current settings</span></header>
<main><div id="side"><div id="sidebtn"><button id="selall" title="tick every usable event and compute each with the current settings">Select all (run all)</button><button id="alloff" title="untick everything and cancel the queued batch">All off</button><button id="rescan" title="look for new runs / events now (a page reload does the same)">↻ runs</button><button id="reindex" title="update the run index (~/data/run_db) with new / changed .h5 files; lookups never update it on their own">⟳ index</button></div>
<div id="fltbox"><div class="fltwrap"><input id="flt" type="text" autocomplete="off" spellcheck="false" placeholder="filter: U2=-0.4, Ex>0, drive~chirp, verdict=signal"><div id="sugg"></div></div>
<div class="fltrow"><label class="cb">sort <select id="sortk"></select></label><button id="sortdir" title="ascending / descending">↑</button><button id="expall" title="expand every day">▾ all</button><button id="colall" title="collapse every day">▸ all</button><button id="fltclr" title="clear the filter">clear</button></div>
<div id="flthint" class="hint"></div></div>
<div id="runs"></div></div>
<div id="right">
<form id="pf" onsubmit="return false">
 <div class="row"><b>spectrum</b>
  <label>band low MHz<input type="number" step="0.1" name="band_lo"></label>
  <label>band high MHz<input type="number" step="0.1" name="band_hi"></label>
  <label>zoom span MHz<input type="text" name="zoom_span_mhz" placeholder="auto"></label>
  <label>RBW kHz<input type="number" step="any" name="rbw_khz"></label>
  <label>window<select name="window"></select></label>
  <label>sideband<select name="sideband"><option value="-1">lower (−1)</option><option value="1">upper (+1)</option></select></label>
  <label>LO MHz<input type="text" name="lo_mhz" placeholder="auto"></label></div>
 <div class="row"><b>background</b>
  <label title="RID, RIDs (12400,12402), per-RID events (12400:1,2;12402:3), or self = the shown captures">RID(s) / self<input type="text" class="wide" name="noise" placeholder="none"></label>
  <label title="event numbers of the background run(s); empty = every usable one">events<input type="text" name="noise_events" placeholder="all"></label>
  <label title="part of each background capture, in the time unit; empty = whole record (or tlim)">window t0,t1<input type="text" name="noise_t" placeholder="whole record"></label>
  <button type="button" id="usebg" title="background = the shown run and event(s), over the spectrum window (start/end) or the time zoom of the shown result">use shown event</button>
  <button type="button" id="nobg">clear</button>
  <span class="hint" id="bghint"></span></div>
 <div class="row"><b>time</b>
  <label>time unit<select name="time_unit"><option>us</option><option>ms</option><option>s</option></select></label>
  <label>tlim t0,t1<input type="text" name="tlim" placeholder="whole record"></label>
  <label>decimation<input type="number" name="decimation"></label>
  <label>power unit<select name="power_unit"></select></label>
  <label class="cb"><input type="checkbox" name="db"> dBm</label>
  <label>drive spans<select name="show_drive"><option>measured</option><option>programmed</option><option>off</option></select></label>
  <label>drive MHz<input type="text" name="drive_mhz" placeholder="auto"></label>
  <label>line width<input type="number" step="0.1" name="lw"></label>
  <label>dpi<input type="number" name="dpi"></label></div>
 <div class="row"><b>time zoom</b>
  <label>window<select class="wide" name="zoom_mode"><option value="peak">peak ± width/2</option><option value="manual">start / end</option></select></label>
  <label>peak from<select class="wide" name="zoom_peak"><option value="mean">running mean</option><option value="max">highest point</option></select></label>
  <label>width<input type="number" step="any" name="zoom_width"></label>
  <label>start<input type="text" name="zoom_start"></label>
  <label>end<input type="text" name="zoom_end"></label>
  <label>zoom decim.<input type="number" name="zoom_decimation"></label></div>
 <div class="row"><b><span class="sw"></span> spectrum window</b>
  <label>window<select class="wide" name="fft_mode"><option value="zoom">track time zoom</option><option value="manual">start / end</option><option value="off">off (no 3rd row)</option></select></label>
  <label>start<input type="text" name="fft_start"></label>
  <label>end<input type="text" name="fft_end"></label>
  <label title="a different spectrum window for some events: event=t0,t1 (that event of every run) or rid:event=t0,t1, also =zoom or =off, separated by ;  — every other event uses the window setting">per event<input type="text" class="wide" name="fft_t_events" placeholder="e.g. 12405:1=9,11; 12405:4=20,25"></label>
  <button type="button" id="setev" title="the shown event(s) get start / end as their own spectrum window (other events keep the window setting)">set for shown event</button>
  <button type="button" id="clrev" title="the shown event(s) go back to the window setting">clear shown</button>
  </div>
 <div class="row"><b>signal test</b>
  <label title="where the signal is judged: the trigger condition (the persist_us before the trigger: what the board saw), the time zoom, or a given start / end">detection window<select class="wide" name="det_mode"><option value="trigger">trigger condition</option><option value="zoom">time zoom</option><option value="manual">start / end</option></select></label>
  <label>start<input type="text" name="det_start"></label>
  <label>end<input type="text" name="det_end"></label>
  <label title="reference level: t0,t1 in the time unit; empty = the pre-trigger part 5 ms clear of the trigger (last 30 % of a record without one)">baseline t0,t1<input type="text" name="base_t" placeholder="auto"></label>
  <label title="real signal: in-band power in the detection window / baseline at least this">SNR min<input type="number" step="0.05" name="snr_min"></label>
  <label title="real signal: out-of-band power in the detection window within ± this % of its baseline">out-of-band tol. %<input type="number" step="0.5" name="oob_tol_pct"></label>
  <label title="out-of-band = everything outside band ± guard (within 90 % of the Nyquist band)">guard MHz<input type="number" step="0.5" name="oob_guard_mhz"></label>
  <label title="time bins of figure 4 (time unit)">fig. 4 bin<input type="number" step="any" name="rel_bin"></label>
  <button class="pri" id="apply">Apply</button><button id="reset">Defaults</button></div>
</form>
<div id="bar"><button id="multi">Plot selected</button><button id="save">Save PNGs</button><label class="cb" title="one drive figure per shown run, measured on its first shown event"><input type="checkbox" id="showdrive" checked> drive figure</label><span id="msg"></span></div>
<div id="figs"></div>
<div id="drive"></div>
<div id="sum"></div>
</div></main>
<div id="modal" class="modal" hidden><div class="mbox"><div class="mhead"><b id="mtitle"></b><span class="sp"></span><a id="mopen" target="_blank">open image in a new tab</a><button id="mclose" title="close (Esc)">✕</button></div><div id="mbody"></div></div></div>
<script>
const DEF=__DEFAULTS__, WINS=__WINDOWS__, UNITS=__UNITS__;
const F=document.getElementById('pf');
F.window.innerHTML=WINS.map(w=>`<option>${w}</option>`).join('');
F.power_unit.innerHTML=UNITS.map(w=>`<option>${w}</option>`).join('');
function modes(){const zm=F.zoom_mode.value==='manual';
 F.det_start.disabled=F.det_end.disabled=F.det_mode.value!=='manual';
 F.zoom_start.disabled=F.zoom_end.disabled=!zm; F.zoom_peak.disabled=F.zoom_width.disabled=zm;
 const fm=F.fft_mode.value==='manual'; F.fft_start.title=F.fft_end.title=fm?'spectrum window of every event':'used by "set for shown event" (window setting is not start / end)';
 const u=F.time_unit.value; for(const k of ['zoom_start','zoom_end','fft_start','fft_end','det_start','det_end'])F[k].placeholder=u;}
F.zoom_mode.onchange=F.fft_mode.onchange=F.time_unit.onchange=F.det_mode.onchange=modes;
function setForm(p){for(const k in DEF){const el=F.elements[k];if(!el)continue;
 const v=(p&&k in p)?p[k]:DEF[k]; if(el.type==='checkbox')el.checked=!!v; else el.value=(v===null?'':v);} modes();}
function getForm(){const p={};for(const k in DEF){const el=F.elements[k];if(!el)continue;
 p[k]=el.type==='checkbox'?el.checked:el.value;}return p;}
let saved={};try{saved=JSON.parse(localStorage.getItem('ftv1_params')||'{}')}catch(e){}
setForm(saved);
let RUNS=[], flat=[], cur=null, curKey=null, poll=null, curRes=null;
const sel=new Set();
function evid(r,n){return r+':'+n}
const post=async(u,b)=>(await fetch(u,{method:'POST',body:JSON.stringify(b)})).json();
async function fetchRuns(){RUNS=await (await fetch('/api/runs')).json(); collectNames();}
// ---- run parameters, filter, sort, day groups -------------------------------------------
// event-level names (the default-parameter ft_v2 result of each event, once computed)
const EVK={n:e=>e.n, amp:e=>e.amp, iso:e=>e.iso, n_gaps:e=>e.n_gaps,
 verdict:e=>e.m&&e.m.verdict, snr:e=>e.m&&e.m.snr, oob_ratio:e=>e.m&&e.m.oob_ratio, leak:e=>e.m&&e.m.leak,
 d_oob:e=>e.m&&e.m.d_oob, d_in:e=>e.m&&e.m.d_in, p_oob_base:e=>e.m&&e.m.p_oob_base, p_in_base:e=>e.m&&e.m.p_in_base,
 in_max:e=>e.m&&e.m.in_max, in_mean:e=>e.m&&e.m.in_mean, peak_t:e=>e.m&&e.m.peak_t};
const EVDESC={n:'event number',amp:'board trigger amplitude',iso:'event time',n_gaps:'ring gaps',
 verdict:'ft_v2 test: signal / broadband / below SNR / no data',snr:'in-band P(det)/P(baseline)',oob_ratio:'out-of-band P(det)/P(baseline)',
 leak:'ΔP_oob / ΔP_in',d_oob:'ΔP out-of-band',d_in:'ΔP in-band',p_oob_base:'out-of-band baseline',p_in_base:'in-band baseline',
 in_max:'max in-band power',in_mean:'mean in-band power',peak_t:'in-band peak time'};
const METRIC=new Set(['verdict','snr','oob_ratio','leak','d_oob','d_in','p_oob_base','p_in_base','in_max','in_mean','peak_t']);
const FAV=['kind','Ex','Ey','Ez','U1','U2','U3','U4','U5','ring','tip_V','valon','drive','date','label','rid','verdict','snr','oob_ratio','leak','setup',
 'rfsoc_pulse_voltage','rfsoc_pulse_freq','rfsoc_persist_blocks','rfsoc_persist_track_margin','N_repetition','config_file','cls','n'];
let NAMES=[], VALS={};
function pval(r,e,k){if(e&&k in EVK)return EVK[k](e); return r.params?r.params[k]:undefined}
function collectNames(){const vals={};
 const add=(k,v)=>{if(v===undefined||v===null||v==='')return;(vals[k]=vals[k]||new Set()).add(typeof v==='number'?+v.toPrecision(6):v)};
 for(const r of RUNS){for(const k in (r.params||{}))add(k,r.params[k]);
  for(const e of r.events)if(e.usable)for(const k in EVK)add(k,EVK[k](e));}
 for(const k in EVK)if(!vals[k])vals[k]=new Set();
 VALS={};for(const k in vals){const a=[...vals[k]];a.sort((x,y)=>typeof x==='number'&&typeof y==='number'?x-y:String(x).localeCompare(String(y)));VALS[k]=a;}
 const fav=FAV.filter(k=>k in VALS), rest=Object.keys(VALS).filter(k=>!fav.includes(k)).sort((a,b)=>a.toLowerCase().localeCompare(b.toLowerCase()));
 NAMES=[...fav,...rest];
 const S=document.getElementById('sortk'), cur=S.value||localStorage.getItem('ft_sortk')||'rid';
 S.innerHTML='<option value="rid">RID / time</option><optgroup label="common">'+fav.filter(k=>k!=='rid').map(k=>`<option>${k}</option>`).join('')+
  '</optgroup><optgroup label="all parameters">'+rest.map(k=>`<option>${k}</option>`).join('')+'</optgroup>';
 S.value=NAMES.includes(cur)||cur==='rid'?cur:'rid';}
const OPS=['<=','>=','!=','!~','==','=','<','>','~'];
function parseFilter(txt){const cl=[];
 for(const raw of txt.split(/[,;&]/)){const c=raw.trim(); if(!c)continue;
  const m=c.match(/^([A-Za-z_][\w.]*)\s*(<=|>=|!=|!~|==|=|<|>|~)\s*(.*)$/);
  if(m)cl.push({k:m[1],op:m[2]==='=='?'=':m[2],v:m[3].trim(),known:m[1] in VALS});
  else cl.push({text:c.toLowerCase()});}
 return cl;}
function cmp1(x,op,v){if(x===undefined||x===null)return null;           // null = no value (pending)
 const xn=typeof x==='number'?x:(typeof x==='boolean'?NaN:Number(x)), vn=Number(v);
 const num=v!==''&&!isNaN(vn)&&!isNaN(xn)&&typeof x!=='boolean';
 const xs=String(x).toLowerCase(), vs=v.toLowerCase();
 switch(op){case '=':return num?Math.abs(xn-vn)<=1e-9*Math.max(1,Math.abs(vn)):xs===vs;
  case '!=':return num?Math.abs(xn-vn)>1e-9*Math.max(1,Math.abs(vn)):xs!==vs;
  case '<':return num&&xn<vn; case '<=':return num&&xn<=vn; case '>':return num&&xn>vn; case '>=':return num&&xn>=vn;
  case '~':return xs.includes(vs); case '!~':return !xs.includes(vs);}return false;}
function clauseOK(c,r,e){
 if(c.text!==undefined){const hay=[r.rid,r.label,r.date,r.cls,r.params&&r.params.drive,r.setup&&r.setup.date].join(' ').toLowerCase();return hay.includes(c.text)}
 if(!c.known)return true;                                               // unknown name: ignored (flagged)
 const alts=(c.op==='='||c.op==='~')?c.v.split('|'):[c.v];
 let pend=false;for(const a of alts){const ok=cmp1(pval(r,e,c.k),c.op,a.trim());if(ok)return true;if(ok===null)pend=true}
 return pend?null:false;}
let FILT=[], nPend=0;
function evPass(r,e){let pend=false;for(const c of FILT){const ok=clauseOK(c,r,e);if(ok===false)return false;if(ok===null)pend=true}
 if(pend){nPend++;return false}return true;}
function sortVal(r,e,k){if(k==='rid')return e?r.rid*1e4+e.n:r.rid; const v=pval(r,e,k); return v===undefined||v===null?null:v}
function cmpv(a,b){if(a===null&&b===null)return 0;if(a===null)return 1;if(b===null)return -1;
 return typeof a==='number'&&typeof b==='number'?a-b:String(a).localeCompare(String(b),undefined,{numeric:true})}
let closedDays=new Set();try{closedDays=new Set(JSON.parse(localStorage.getItem('ft_days_closed')||'[]'))}catch(e){}
function saveDays(){try{localStorage.setItem('ft_days_closed',JSON.stringify([...closedDays]))}catch(e){}}
function vclass(e){const v=e.m&&e.m.verdict;return v==='signal'?' v-sig':v==='broadband'?' v-bb':v==='no data'?'':v?' v-low':''}
function evTitle(e){let t=`${e.iso}  amp ${e.amp}  gap since previous ${e.gap_s?e.gap_s.toFixed(1):'-'} s  ring gaps ${e.n_gaps??0}`;
 if(e.m&&e.m.verdict)t+=`\nft_v2 (default settings): ${e.m.verdict} · SNR ${fmt(e.m.snr)} · out-of-band ${fmt(e.m.oob_ratio)} · ΔP_oob/ΔP_in ${fmt(e.m.leak)}`;
 else t+='\nft_v2 result not computed yet';return t}
function buildSide(prev){const S=document.getElementById('runs'), top=S.scrollTop; S.innerHTML=''; flat=[]; let nnew=0;
 const ftxt=document.getElementById('flt').value; FILT=parseFilter(ftxt); nPend=0;
 const sk=document.getElementById('sortk').value||'rid', dir=document.getElementById('sortdir').dataset.dir==='down'?-1:1;
 const evLevel=sk in EVK;
 // filter
 const rows=[];let nev=0,nall=0;
 for(const r of RUNS){const evs=r.events.filter(e=>e.usable);nall+=evs.length;
  const keep=FILT.length?evs.filter(e=>evPass(r,e)):evs;
  if(FILT.length&&!keep.length)continue;
  if(evLevel)keep.sort((a,b)=>dir*cmpv(sortVal(r,a,sk),sortVal(r,b,sk)));
  nev+=keep.length; rows.push({r,keep});}
 // sort runs (event-level key: by the best event of the run)
 const rk=x=>{if(!evLevel)return sortVal(x.r,null,sk);const v=x.keep.map(e=>sortVal(x.r,e,sk)).filter(v=>v!==null);
  return v.length?v.reduce((a,b)=>dir*cmpv(a,b)<=0?a:b):null};
 rows.sort((a,b)=>dir*cmpv(rk(a),rk(b))||a.r.rid-b.r.rid);
 // group by day, newest day first
 const days={};for(const x of rows)(days[x.r.date]=days[x.r.date]||[]).push(x);
 for(const day of Object.keys(days).sort().reverse()){const D=document.createElement('details');D.className='day';D.dataset.day=day;
  D.open=!closedDays.has(day);
  const xs=days[day], ne=xs.reduce((a,x)=>a+x.keep.length,0), ns=xs.reduce((a,x)=>a+x.keep.filter(e=>e.m&&e.m.verdict==='signal').length,0);
  D.innerHTML=`<summary><b>${day}</b> <span class="cnt">· ${xs.length} run${xs.length>1?'s':''} · ${ne} event${ne!==1?'s':''}${ns?` · ${ns} signal`:''}</span></summary>`;
  D.addEventListener('toggle',()=>{D.open?closedDays.delete(day):closedDays.add(day);saveDays();});
  for(const {r,keep} of xs){const d=document.createElement('div');d.className='run';
   const st=r.setup&&(r.setup.schematic||r.setup.readme);
   d.innerHTML=`<h3><span>RID ${r.rid}${r.params&&r.params.bg?'<span class="bgtag" title="background run: tip held at the trap OFF level ('+r.params.tip_V+' V, TTL -> '+r.params.tip_off_V+' V), no electrons expected">BACKGROUND</span>':''}<button class="sbtn" ${st?'':'disabled'} title="${st?'setup / schematic: '+r.setup.date+' ('+r.setup.folder+')':'no setup entry for this RID in setup_configs/INDEX.md'}">setup</button></span><span class="lab">${r.label||''}</span></h3>
   <div class="meta">${r.start} · ${r.n_usable}/${r.n_saved} usable${r.t_trig_ms>0?` · <span class="trig">trigger at ${r.t_trig_ms} ms</span>`:''}</div><div class="evs"></div>`;
   d.querySelector('.sbtn').onclick=ev=>{ev.stopPropagation();showSetup(r)};
   const E=d.querySelector('.evs');
   if(!r.events.length)E.innerHTML='<span class="hint">no saved events</span>';
   const shown=FILT.length?keep:(evLevel?[...keep,...r.events.filter(e=>!e.usable)]:r.events);
   for(const e of shown){const s=document.createElement('span');
    s.className='ev'+(e.usable?vclass(e):' empty'); s.id='ev-'+evid(r.rid,e.n);
    s.title=e.usable?evTitle(e):'empty capture (ring gap = whole record)';
    if(e.usable){s.innerHTML=`<input type="checkbox">${e.n}`;
     const cb=s.querySelector('input'); cb.checked=sel.has(evid(r.rid,e.n));
     if(prev&&!prev.has(evid(r.rid,e.n))){s.classList.add('new');s.title='NEW · '+s.title;nnew++;}
     cb.onclick=ev=>{ev.stopPropagation();const k=evid(r.rid,e.n);cb.checked?sel.add(k):sel.delete(k);};
     s.onclick=()=>show(r.rid,[e.n]); flat.push([r.rid,e.n]);}
    else s.textContent=e.n;
    E.appendChild(s);}
   d.querySelector('h3').onclick=()=>{const u=keep.map(e=>e.n);if(u.length)show(r.rid,u);};
   D.appendChild(d);}
  S.appendChild(D);}
 if(!rows.length)S.innerHTML='<div class="hint" style="padding:10px">no event matches the filter</div>';
 // hint line
 const H=document.getElementById('flthint'), bad=FILT.filter(c=>c.k&&!c.known);
 let h=FILT.length?`${nev} of ${nall} events match`:`${RUNS.length} runs · ${nall} usable events`;
 if(nPend)h+=` · ${nPend} not judged yet (ft_v2 result pending)`;
 if(FILT.some(c=>METRIC.has(c.k))||METRIC.has(sk))h+=' · snr / oob / verdict = default settings';
 H.innerHTML=h+(bad.length?` · <span class="bad">unknown: ${bad.map(c=>c.k).join(', ')} (ignored)</span>`:'');
 document.getElementById('flt').classList.toggle('bad',bad.length>0);
 S.scrollTop=top; mark(); return nnew;}
function rebuild(){buildSide(null);dots();try{localStorage.setItem('ft_filter',document.getElementById('flt').value)}catch(e){}}
// ---- suggestions (type a parameter name, then a value) ------------------------------------
const FI=document.getElementById('flt'), SG=document.getElementById('sugg');
let sgItems=[], sgOn=-1, fltT=null;
function curClause(){const v=FI.value, pos=FI.selectionStart??v.length, head=v.slice(0,pos);
 const i=Math.max(head.lastIndexOf(','),head.lastIndexOf(';'),head.lastIndexOf('&'))+1;
 let j=v.slice(pos).search(/[,;&]/); j=j<0?v.length:pos+j; return {i,j,text:v.slice(i,j)}}
function sgShow(){const {text}=curClause(), t=text.trimStart(), m=t.match(/^([A-Za-z_][\w.]*)\s*(<=|>=|!=|!~|==|=|<|>|~)\s*(.*)$/);
 sgItems=[];
 if(!m){const q=t.trim().toLowerCase();
  const sc=k=>{const l=k.toLowerCase();return l.startsWith(q)?0:l.includes(q)?1:2};
  sgItems=NAMES.filter(k=>!q||sc(k)<2).sort((a,b)=>sc(a)-sc(b)).slice(0,14).map(k=>{const vs=VALS[k]||[];
   const pv=vs.length?(typeof vs[0]==='number'&&vs.length>3?`${vs[0]} … ${vs[vs.length-1]} (${vs.length})`:vs.slice(0,4).join(', ')+(vs.length>4?' …':'')):(EVDESC[k]||'');
   return {label:k,hint:(EVDESC[k]&&vs.length?EVDESC[k]+' · ':'')+pv,ins:k+'='}});}
 else if(m[1] in VALS){const q=m[3].toLowerCase(), op=m[2]==='=='?'=':m[2];
  sgItems=(VALS[m[1]]||[]).filter(v=>String(v).toLowerCase().includes(q)).slice(0,20).map(v=>({label:String(v),hint:m[1],ins:m[1]+op+v}));}
 sgOn=sgItems.length?0:-1;
 SG.innerHTML=sgItems.map((x,i)=>`<div class="${i===sgOn?'on':''}" data-i="${i}"><b>${x.label}</b><span>${x.hint||''}</span></div>`).join('');
 SG.style.display=sgItems.length&&document.activeElement===FI?'block':'none';}
function sgPick(i){const x=sgItems[i]; if(!x)return; const {i:a,j:b}=curClause(), v=FI.value;
 const lead=v.slice(a,b).match(/^\s*/)[0];
 FI.value=v.slice(0,a)+lead+x.ins+v.slice(b); const p=a+lead.length+x.ins.length; FI.setSelectionRange(p,p);
 FI.focus(); sgShow(); rebuild();}
SG.onmousedown=e=>{const d=e.target.closest('div[data-i]');if(d){e.preventDefault();sgPick(+d.dataset.i)}};
FI.addEventListener('input',()=>{sgShow();clearTimeout(fltT);fltT=setTimeout(rebuild,150)});
FI.addEventListener('focus',sgShow); FI.addEventListener('click',sgShow);
FI.addEventListener('blur',()=>setTimeout(()=>SG.style.display='none',120));
FI.addEventListener('keydown',e=>{const open=SG.style.display==='block'&&sgItems.length;
 if(e.key==='ArrowDown'&&open){sgOn=(sgOn+1)%sgItems.length;e.preventDefault()}
 else if(e.key==='ArrowUp'&&open){sgOn=(sgOn-1+sgItems.length)%sgItems.length;e.preventDefault()}
 else if((e.key==='Tab'||e.key==='Enter')&&open&&sgOn>=0){e.preventDefault();sgPick(sgOn);return}
 else if(e.key==='Escape'){SG.style.display='none';return}
 else if(e.key===','){setTimeout(sgShow,0);return}
 else return;
 [...SG.children].forEach((d,i)=>d.classList.toggle('on',i===sgOn)); const on=SG.children[sgOn]; if(on)on.scrollIntoView({block:'nearest'});});
try{FI.value=localStorage.getItem('ft_filter')||''}catch(e){}
document.getElementById('sortk').onchange=e=>{try{localStorage.setItem('ft_sortk',e.target.value)}catch(_){}rebuild()};
const SD=document.getElementById('sortdir');
try{SD.dataset.dir=localStorage.getItem('ft_sortdir')||'up'}catch(e){SD.dataset.dir='up'}
SD.textContent=SD.dataset.dir==='down'?'↓':'↑';
SD.onclick=()=>{SD.dataset.dir=SD.dataset.dir==='down'?'up':'down';SD.textContent=SD.dataset.dir==='down'?'↓':'↑';
 try{localStorage.setItem('ft_sortdir',SD.dataset.dir)}catch(e){}rebuild()};
document.getElementById('expall').onclick=()=>{closedDays.clear();saveDays();document.querySelectorAll('details.day').forEach(d=>d.open=true)};
document.getElementById('colall').onclick=()=>{document.querySelectorAll('details.day').forEach(d=>{d.open=false;closedDays.add(d.dataset.day)});saveDays()};
document.getElementById('fltclr').onclick=()=>{FI.value='';rebuild()};
// ---- setup / schematic popup ---------------------------------------------------------------
const MOD=document.getElementById('modal');
function closeSetup(){MOD.hidden=true}
document.getElementById('mclose').onclick=closeSetup;
MOD.onclick=e=>{if(e.target===MOD)closeSetup()};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!MOD.hidden)closeSetup()});
async function showSetup(r){const s=r.setup; if(!s)return;
 document.getElementById('mtitle').textContent=`RID ${r.rid} · setup ${s.date} · setup_configs/${s.folder}`;
 const A=document.getElementById('mopen'); A.style.display=s.schematic?'':'none'; if(s.schematic)A.href='/setup/'+s.schematic;
 const P=r.params||{}, keys=['config_file','kind','ring','tip_V','tip_off_V','Ex','Ey','Ez','U1','U2','U3','U4','U5','valon','drive','rfsoc_pulse_voltage','rfsoc_pulse_freq','rfsoc_persist_us','rfsoc_persist_blocks','rfsoc_persist_track_margin','N_repetition'];
 const tab='<table>'+keys.filter(k=>P[k]!==undefined).map(k=>`<tr><td>${k}</td><td>${P[k]}</td></tr>`).join('')+'</table>';
 const B=document.getElementById('mbody');
 B.innerHTML=`<div class="hint">${s.notes||''} · RIDs ${s.rid0}–${s.rid1??'(open)'}</div>`+
  (s.schematic?`<img id="mimg" src="/setup/${s.schematic}" alt="schematic">`:'<div class="hint">no schematic image in this folder</div>')+
  `<details open><summary>timing (as programmed for this run)</summary><div class="hint" id="mtimhint">drawing the timing diagram…</div><img id="mtim" src="/timing/${r.rid}.png" alt="timing diagram" style="max-width:100%;cursor:zoom-in"></details>`+
  `<details open><summary>this run's settings</summary>${tab}</details>`+
  (s.readme?`<details><summary>README (setup_configs/${s.readme})</summary><pre id="mread">loading…</pre></details>`:'');
 const I=document.getElementById('mimg'); if(I)I.onclick=()=>I.classList.toggle('full');
 const TI=document.getElementById('mtim'), TH=document.getElementById('mtimhint');
 if(TI){TI.onload=()=>{if(TH)TH.remove()};TI.onerror=()=>{if(TH)TH.textContent='no timing diagram for this run';TI.remove()};TI.onclick=()=>window.open(TI.src,'_blank')}
 MOD.hidden=false;
 if(s.readme){try{const t=await (await fetch('/setup/'+s.readme)).text();const el=document.getElementById('mread');if(el)el.textContent=t}catch(e){}}}
async function refreshRuns(){const prev=new Set(flat.map(x=>evid(x[0],x[1])));
 try{await fetchRuns()}catch(e){msg('could not re-read the runs',true);return}
 const nnew=buildSide(prev); dots();
 try{localStorage.setItem('ft_seen_events',JSON.stringify(flat.map(x=>evid(x[0],x[1]))))}catch(e){}
 msg(nnew?`${nnew} new event${nnew>1?'s':''} (outlined green; their default plots are computed in the background)`:`no new events · ${RUNS.length} runs, ${flat.length} usable events`);}
async function load(){await fetchRuns();
 let seen=null;try{const v=JSON.parse(localStorage.getItem('ft_seen_events')||'null');if(Array.isArray(v))seen=new Set(v)}catch(e){}
 const nnew=buildSide(seen);
 if(nnew&&nnew<flat.length)msg(`${nnew} new event${nnew>1?'s':''} since your last visit (outlined green)`);
 try{localStorage.setItem('ft_seen_events',JSON.stringify(flat.map(x=>evid(x[0],x[1]))))}catch(e){}
 const hs=location.hash.slice(1).split(';').map(x=>x.split(':')).filter(h=>h.length===2&&h[0]);
 if(hs.length)showItems(hs.map(h=>[+h[0],h[1].split(',').map(Number)])); else if(flat.length)show(flat[0][0],[flat[0][1]]);
 dots();
}
async function dots(){try{const j=await post('/api/cached',{params:getForm()}); if(j.error)return;
 const on=new Set(j.done.map(x=>evid(x[0],x[1])));
 document.querySelectorAll('.ev').forEach(el=>el.classList.toggle('cached',on.has(el.id.slice(3))));}catch(e){}}
function mark(){document.querySelectorAll('.ev.cur').forEach(x=>x.classList.remove('cur'));
 if(cur)for(const [r,evs] of cur.items)for(const n of evs){const el=document.getElementById('ev-'+evid(r,n));if(el)el.classList.add('cur');}}
function itemsLabel(items){return items.map(([r,e])=>`RID ${r} · event${e.length>1?'s':''} ${e.join(', ')}`).join(' + ')}
const msg=(t,err)=>{const m=document.getElementById('msg');m.textContent=t;m.className=err?'err':''};
function show(rid,events){return showItems([[rid,events]])}
async function showItems(items){cur={items,rid:items[0][0],events:items[0][1]};curRes=null;mark();
 location.hash=items.map(([r,e])=>r+':'+e.join(',')).join(';');
 const el=document.getElementById('ev-'+evid(items[0][0],items[0][1][0]));if(el)el.scrollIntoView({block:'nearest'});
 const params=getForm();try{localStorage.setItem('ftv1_params',JSON.stringify(params))}catch(e){}
 bghint();
 if(poll)clearTimeout(poll);
 const j=await post('/api/ft',{items,params}); if(j.error){msg(j.error,true);return}
 curKey=j.key; render(j,Date.now()); showDrive(items);}
let driveGen=0, driveKeys=[];
try{document.getElementById('showdrive').checked=localStorage.getItem('ft_showdrive')!=='0'}catch(e){}
async function showDrive(items){const D=document.getElementById('drive'), gen=++driveGen; driveKeys=[];
 if(!document.getElementById('showdrive').checked){D.innerHTML='';return}
 D.innerHTML=items.map(([r,e])=>`<div id="dr-${r}"><div class="hint">drive · RID ${r}: queued…</div></div>`).join('');
 for(const [r,e] of items){const j=await post('/api/drive',{rid:r,event:e[0],params:{dpi:F.dpi.value}});
  if(gen!==driveGen)return;
  if(j.error){const el=document.getElementById('dr-'+r);if(el)el.innerHTML=`<div class="hint err">drive · RID ${r}: ${j.error}</div>`;continue}
  driveKeys.push(j.key); pollDrive(j.key,r,e[0],gen,Date.now(),j);}}
function pollDrive(key,r,ev,gen,t0,j){if(gen!==driveGen)return;const el=document.getElementById('dr-'+r);if(!el)return;
 if(j.status==='done'){el.innerHTML=`<div class="hint">drive · RID ${r} · programmed + measured on event ${j.event??ev}${j.trigger_ms>0?' · trigger '+j.trigger_ms.toFixed(3)+' ms':''}${j.bursts&&j.bursts.length?' · first burst '+j.bursts[0].t_on.toFixed(3)+' ms':''}</div><img src="/png/${key}_drive.png">`;return}
 if(j.status==='error'){el.innerHTML=`<div class="hint err">drive · RID ${r}: ${j.error}</div>`;return}
 el.querySelector('.hint').textContent=`drive · RID ${r}: ${j.status}${j.queue_pos?' (queue position '+j.queue_pos+')':''} · ${((Date.now()-t0)/1000).toFixed(0)} s`;
 setTimeout(async()=>{try{pollDrive(key,r,ev,gen,t0,await (await fetch('/api/status?key='+key)).json())}catch(e){}},1000);}
document.getElementById('showdrive').onchange=e=>{try{localStorage.setItem('ft_showdrive',e.target.checked?'1':'0')}catch(_){}
 if(cur)showDrive(cur.items);};
async function check(key,t0){if(key!==curKey)return;
 const j=await (await fetch('/api/status?key='+key)).json(); render(j,t0);}
const fmt=(x)=>x==null?'-':Number(x).toPrecision(4);
function render(j,t0){const key=curKey, lab=itemsLabel(cur.items);
 if(j.status==='done'){curRes=j;
  msg(`${lab} · ${j.seconds?j.seconds.toFixed(1)+' s':''}`);
  const u=j.params.time_unit;
  document.getElementById('figs').innerHTML=`<img src="/png/${key}_freq.png"><div class="hint">drag across a time panel = set that event's spectrum window (dashed until you press Apply; set several events, then Apply once) · double-click a panel = back to the window setting</div><div class="tw"><img id="timg" draggable="false" src="/png/${key}_time.png"><div class="selbox"></div><div class="seltip"></div></div>`+(j.has_win?`<img src="/png/${key}_win.png">`:'')+(j.has_oob?`<img src="/png/${key}_oob.png">`:'');
  attachDrag(document.getElementById('timg'),j.time_axes||[],u);
  let s=`RBW ${(j.rbw_hz/1e3).toPrecision(3)} kHz, in-band power in ${j.unit}\n`;
  if(j.background)s+=`${j.background.label}: mean ${j.background.level.toPrecision(4)} ± ${j.background.sd.toPrecision(3)}\n`;
  for(const e of j.per_event)s+=`${e.label.padEnd(26)}${e.t_trig!=null?'  trigger '+fmt(e.t_trig)+' '+u:''} mean ${fmt(e.mean).padStart(9)}  max ${fmt(e.max).padStart(9)}  peak ${fmt(e.peak_t)} ${u}  zoom ${fmt(e.zoom_t[0])}–${fmt(e.zoom_t[1])} ${u}`+(e.fft_t?`  spectrum window ${fmt(e.fft_t[0])}–${fmt(e.fft_t[1])} ${u} (RBW ${e.rbw_win?(e.rbw_win/1e3).toPrecision(3):'-'} kHz)`:'')+'\n'
   +(e.oob?`${''.padEnd(26)}signal test: ${e.oob.verdict.toUpperCase()} · SNR ${fmt(e.oob.snr)} (min ${e.oob.snr_min}) · out-of-band P(det)/P(base) ${e.oob.oob_ratio==null?'-':e.oob.oob_ratio.toFixed(4)} (tol ±${(100*e.oob.oob_tol).toPrecision(3)} %) · ΔP_oob ${fmt(e.oob.d_oob)} ${e.oob.unit} · ΔP_in ${fmt(e.oob.d_in)} ${e.oob.unit} · ΔP_oob/ΔP_in ${fmt(e.oob.leak)} · det ${fmt(e.oob.det[0])}–${fmt(e.oob.det[1])} · baseline ${fmt(e.oob.base[0])}–${fmt(e.oob.base[1])} ${u}${e.oob.note?' ('+e.oob.note+')':''}\n`:'');
  document.getElementById('sum').textContent=s;
  if(cur.items.length===1&&cur.items[0][1].length===1){const el=document.getElementById('ev-'+evid(cur.items[0][0],cur.items[0][1][0]));if(el)el.classList.add('cached');}
 } else if(j.status==='error'){msg(`${lab}: ${j.error}`,true);document.getElementById('figs').innerHTML='';
  document.getElementById('sum').textContent=j.log||'';}
 else{const w=((Date.now()-t0)/1000).toFixed(0);
  msg(`${lab}: ${j.status}${j.queue_pos?' (queue position '+j.queue_pos+')':''} · ${w} s (≈8 s per event)`);
  poll=setTimeout(()=>check(key,t0),800);}}
function step(d){const vis=flat.filter(([r,n])=>{const el=document.getElementById('ev-'+evid(r,n));const D=el&&el.closest('details.day');return !D||D.open});
 if(!cur||!vis.length)return;let i=vis.findIndex(x=>x[0]===cur.rid&&x[1]===cur.events[0]);
 i=i<0?(d>0?0:vis.length-1):Math.min(vis.length-1,Math.max(0,i+d));show(vis[i][0],[vis[i][1]]);}
document.addEventListener('keydown',e=>{if(['INPUT','SELECT'].includes(e.target.tagName)||!MOD.hidden)return;
 if(e.key==='j'||e.key==='ArrowDown'){step(1);e.preventDefault()} if(e.key==='k'||e.key==='ArrowUp'){step(-1);e.preventDefault()}});
let lastApplied=F.fft_t_events.value, pendDraw=null;
function needApply(){document.getElementById('apply').classList.toggle('need',F.fft_t_events.value.trim()!==lastApplied.trim());if(pendDraw)pendDraw();}
const apply=()=>{lastApplied=F.fft_t_events.value;document.getElementById('apply').classList.remove('need');if(cur)showItems(cur.items);dots();};
document.getElementById('apply').onclick=apply;
F.addEventListener('keydown',e=>{if(e.key==='Enter')apply()});
document.getElementById('reset').onclick=()=>{setForm({});apply()};
document.getElementById('multi').onclick=()=>{if(!sel.size){msg('tick events first',true);return}
 const by={};for(const k of sel){const [r,n]=k.split(':').map(Number);(by[r]=by[r]||[]).push(n)}
 showItems(Object.keys(by).map(Number).sort((a,b)=>a-b).map(r=>[r,by[r].sort((a,b)=>a-b)]));};
function bghint(){const v=F.noise.value.trim(), h=document.getElementById('bghint');
 if(!v){h.textContent='';return}
 h.textContent=`reference: ${v==='self'?'the shown captures':'RID '+v}${F.noise_events.value.trim()?' · events '+F.noise_events.value:''}${F.noise_t.value.trim()?' · '+F.noise_t.value+' '+F.time_unit.value:' · whole record'} — kept while browsing`;}
F.noise.oninput=F.noise_events.oninput=F.noise_t.oninput=bghint;
document.getElementById('usebg').onclick=()=>{if(!cur){msg('show an event first',true);return}
 let w=null;
 if(F.fft_mode.value==='manual'&&F.fft_start.value&&F.fft_end.value)w=[F.fft_start.value,F.fft_end.value];
 else if(curRes&&curRes.per_event&&curRes.per_event.length){const e=curRes.per_event[0];const z=e.fft_t||e.zoom_t;if(z)w=z.map(x=>Number(x).toPrecision(5));}
 if(cur.items.length===1){F.noise.value=cur.items[0][0];F.noise_events.value=cur.items[0][1].join(',');}
 else{F.noise.value=cur.items.map(([r,e])=>r+':'+e.join(',')).join(';');F.noise_events.value='';}
 F.noise_t.value=w?w.join(','):''; bghint();
 msg('background set from the shown result: press Apply (it stays fixed while you browse other runs)');};
function fevParse(v){return v.split(';').map(x=>x.trim()).filter(Boolean).map(x=>{const i=x.indexOf('=');return i<0?[x,'']:[x.slice(0,i).trim(),x.slice(i+1).trim()]})}
function fevSet(val,keys){if(!keys){if(!cur){msg('show an event first',true);return false}
 keys=cur.items.flatMap(([r,e])=>e.map(n=>r+':'+n));}
 const a=fevParse(F.fft_t_events.value).filter(([k])=>!keys.includes(k));
 if(val!==null)for(const k of keys)a.push([k,val]);
 F.fft_t_events.value=a.map(([k,v])=>k+'='+v).join('; ');return true}
document.getElementById('setev').onclick=()=>{const a=F.fft_start.value.trim(), b=F.fft_end.value.trim();
 if(!a||!b||!(Number(b)>Number(a))){msg('type the spectrum window start < end first',true);return}
 if(fevSet(a+','+b)){needApply();msg('per-event window set: press Apply to redraw');}};
function attachDrag(img,geo,u){const wrap=img.parentElement, box=wrap.querySelector('.selbox'), tip=wrap.querySelector('.seltip');
 if(!geo.length){img.style.cursor='default';return}
 const fr=ev=>{const r=img.getBoundingClientRect();return [(ev.clientX-r.left-img.clientLeft)/img.clientWidth,(ev.clientY-r.top-img.clientTop)/img.clientHeight]};   // inside the border
 const at=(x,y)=>geo.find(g=>x>=g.x0&&x<=g.x1&&y>=g.y0&&y<=g.y1);
 const clip=(g,x)=>Math.min(g.x1,Math.max(g.x0,x));
 const tOf=(g,x)=>g.xlim[0]+(clip(g,x)-g.x0)/(g.x1-g.x0)*(g.xlim[1]-g.xlim[0]);
 const p5=v=>Number(v.toPrecision(5));
 let st=null;
 function draw(x){const a=Math.min(st.x,x), b=Math.max(st.x,x), W=img.clientWidth, H=img.clientHeight;
  const L=img.clientLeft, T=img.clientTop;
  Object.assign(box.style,{display:'block',left:(L+a*W)+'px',width:((b-a)*W)+'px',top:(T+st.g.y0*H)+'px',height:((st.g.y1-st.g.y0)*H)+'px'});
  tip.textContent=`RID ${st.g.rid} ev ${st.g.event}: ${p5(tOf(st.g,a))}–${p5(tOf(st.g,b))} ${u}`;
  Object.assign(tip.style,{display:'block',left:(L+a*W)+'px',top:Math.max(0,T+st.g.y0*H-20)+'px'});}
 img.onmousedown=ev=>{if(ev.button!==0)return;const [x,y]=fr(ev), g=at(x,y); if(!g)return; ev.preventDefault();
  st={g,x:clip(g,x)}; draw(st.x);
  const mv=e=>draw(clip(st.g,fr(e)[0]));
  const up=e=>{window.removeEventListener('mousemove',mv);window.removeEventListener('mouseup',up);
   const g=st.g, x2=clip(g,fr(e)[0]), a=Math.min(st.x,x2), b=Math.max(st.x,x2); st=null;
   box.style.display=tip.style.display='none';
   if((b-a)*img.clientWidth<4)return;                       // a click, not a drag
   const t0=p5(tOf(g,a)), t1=p5(tOf(g,b));
   fevSet(t0+','+t1,[g.rid+':'+g.event]); needApply();
   msg(`RID ${g.rid} event ${g.event}: spectrum window ${t0}–${t1} ${u} set (dashed). Drag other events too, then press Apply`);};
  window.addEventListener('mousemove',mv); window.addEventListener('mouseup',up);};
 img.ondblclick=ev=>{const [x,y]=fr(ev), g=at(x,y); if(!g)return;
  fevSet(null,[g.rid+':'+g.event]); needApply(); msg(`RID ${g.rid} event ${g.event}: back to the window setting (press Apply)`);};
 // dashed boxes = per-event windows set but not yet applied (the applied ones are amber in the PNG)
 pendDraw=()=>{wrap.querySelectorAll('.pend').forEach(x=>x.remove());
  const ent=fevParse(F.fft_t_events.value), W=img.clientWidth, H=img.clientHeight, L=img.clientLeft, T=img.clientTop;
  for(const g of geo){let v=null;
   for(const [k,val] of ent){if(k===g.rid+':'+g.event)v=val;else if(k===String(g.event)&&v===null)v=val;}
   const m=v&&v.match(/^\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*$/); if(!m)continue;
   const w=[Number(m[1]),Number(m[2])];
   const pe=((curRes&&curRes.per_event)||[]).find(e=>e.rid===g.rid&&e.event===g.event);
   const same=(a,b)=>Math.abs(a-b)<=1e-6*(Math.abs(b)+1);
   if(pe&&pe.fft_t&&same(pe.fft_t[0],w[0])&&same(pe.fft_t[1],w[1]))continue;     // already shown
   const fx=t=>g.x0+(Math.min(g.xlim[1],Math.max(g.xlim[0],t))-g.xlim[0])/(g.xlim[1]-g.xlim[0])*(g.x1-g.x0);
   const a=fx(w[0]), b=fx(w[1]); if(!(b>a))continue;                              // outside this panel
   const d=document.createElement('div'); d.className='pend';
   d.title=`pending: RID ${g.rid} ev ${g.event} ${w[0]}–${w[1]} ${u} (press Apply)`;
   Object.assign(d.style,{left:(L+a*W)+'px',width:Math.max(2,(b-a)*W)+'px',top:(T+g.y0*H)+'px',height:((g.y1-g.y0)*H)+'px'});
   wrap.appendChild(d);}};
 if(img.complete)pendDraw(); else img.addEventListener('load',pendDraw);}
window.addEventListener('resize',()=>{if(pendDraw)pendDraw();});
document.getElementById('clrev').onclick=()=>{if(fevSet(null)){needApply();msg('per-event window removed: press Apply to redraw');}};
F.fft_t_events.oninput=needApply;
document.getElementById('nobg').onclick=()=>{F.noise.value=F.noise_events.value=F.noise_t.value='';bghint();apply();};
document.getElementById('rescan').onclick=refreshRuns;
document.getElementById('reindex').onclick=async()=>{const b=document.getElementById('reindex');b.disabled=true;
 msg('updating the run index…');
 try{const j=await post('/api/reindex',{}); msg(j.error?'run index: '+j.error:`run index updated · ${j.n} run(s) reindexed, ${j.total} in the index (${j.s} s)`,!!j.error);}
 catch(e){msg('run index update failed: '+e,true)} finally{b.disabled=false}};
document.getElementById('selall').onclick=async()=>{
 document.querySelectorAll('.ev input').forEach(c=>{c.checked=true;sel.add(c.parentElement.id.slice(3))});
 const j=await post('/api/batch',{items:flat,params:getForm()});
 msg(j.error?j.error:`computing all ${j.n} events with the current settings (already computed ones are skipped)`,!!j.error);};
document.getElementById('alloff').onclick=async()=>{sel.clear();
 document.querySelectorAll('.ev input').forEach(c=>c.checked=false);
 const j=await post('/api/cancel',{}); msg(`all off · ${j.dropped||0} queued jobs cancelled`);};
document.getElementById('save').onclick=async()=>{if(!curKey)return;
 const j=await post('/api/save',{key:curKey,drive_keys:driveKeys}); msg(j.error?j.error:'saved '+j.saved.join('  '),!!j.error)};
let lastPw=null, lastSide=0;
async function prog(){try{const p=await (await fetch('/api/progress')).json(); const parts=[];
 // new default results = new snr / verdict for the sidebar: re-read the runs (at most every 15 s)
 if(lastPw!==null&&p.prewarm_done!==lastPw&&Date.now()-lastSide>15000){lastSide=Date.now();
  try{await fetchRuns();buildSide(null);}catch(e){}}
 lastPw=p.prewarm_done;
 if(p.batch_total)parts.push(`all events: ${p.batch_done}/${p.batch_total}`);
 if(p.prewarm_total&&p.prewarm_done<p.prewarm_total)parts.push(`pre-computing defaults ${p.prewarm_done}/${p.prewarm_total}`);
 document.getElementById('prog').textContent=parts.join(' · ');
 if(p.queued)dots();}catch(e){}
 setTimeout(prog,3000)}
load();prog();
</script></body></html>
"""

if __name__ == "__main__":
    main()
