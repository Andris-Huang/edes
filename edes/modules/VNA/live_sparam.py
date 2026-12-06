"""Live, host-calibrated S-parameter viewer for the NanoVNA.

The NanoVNA cannot load the ``.cal`` files written by pynanovna, so the
calibration has to be applied on the computer.  ``pynanovna`` already does that
inside ``VNA.stream()``: every sweep that comes off the USB link is corrected
with whatever calibration was loaded with ``VNA.load_calibration()``.  This
module wraps that stream in a continuously updating plot, so the corrected
S-parameters can be watched while the device under test is being tuned - no
calibration on the NanoVNA side needed.

Usage (command line, frequencies in MHz)::

    python -m edes.modules.VNA.live_sparam --start 150 --stop 300
    python live_sparam.py --start 150 --stop 300 --points 301 --avg 4
    python live_sparam.py --start 150 --stop 300 --cal calibration_files/my.cal
    python live_sparam.py --start 150 --stop 200 --params S11 --ylim -30 0

With no ``--cal`` the newest calibration file in ``calibration_files/`` whose
frequency range covers the requested sweep is used.

Usage (notebook / interactive)::

    from edes.modules.VNA.live_sparam import live_sparam
    live = live_sparam(150e6, 300e6, points=301, avg=4)

Keys, while the plot window has focus::

    s / Save    record the current (averaged) trace: a dialog asks for the instrument (DUT), port coupling,
                hot-end connection, conditions; data -> /home/electron/data/VNA_data/artiq_<RID>_<time>/,
                an ARTIQ run (VNARecord) + run_db entry, and a measurement entry in
                setup_configs/components/<instrument>.json (see vna_record.py)
    w           quick save: CSV + .json sidecar in --save-dir (no RID, no instrument)
    h / c       hold the current trace as a dashed reference / clear it
    r           reset the averaging buffer
    a           rescale the y axes to the current trace (overrides --ylim once)
    l           snap back to the fixed limits given by --ylim / --ylim-phase
    p           toggle phase unwrapping
    k           toggle the assumed coupling branch (under/over) behind Qc and Qi
    f           re-centre the sweep on the marker
    z / x       zoom the sweep in / out by 2x around the marker
    left/right  shift the sweep by 10 % of the span
    q           quit

The saved CSV has the ``S11, S21, freq`` columns used everywhere else in this
directory, so ``VNA_utils`` and the ``GUI_fit_*`` scripts can read it directly.

The same viewer with buttons (calibration file, range, scale, mode, Save) is the ARTIQ dashboard applet
``vna_live`` (artiq/src/artiq/applets/vna_live.py, VNA via ``vna_stream.py`` in env e).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import importlib.util
import json
import os
import time
from collections import deque

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from edes.utils.plotting import big_plt_font

HERE = os.path.dirname(os.path.abspath(__file__))
CAL_DIR = os.path.join(HERE, "calibration_files")

# Traces are dense; the repo-wide font settings use a thick default line.
TRACE_LW = 1.2


def use_interactive_backend():
    """Select a GUI backend that actually works in this environment.

    Both PyQt5 and PyQt6 are installed in the `e` conda env, but the PyQt6
    platform plugin is built against a mismatched Qt and aborts the process
    (SIGABRT, so it cannot be caught) when a window is created.  Bindings are
    therefore probed with find_spec and Qt5 is preferred, the same choice
    GUI_fit_S11.py makes.
    """
    if importlib.util.find_spec("PyQt5") is not None:
        backend = "Qt5Agg"
    elif importlib.util.find_spec("tkinter") is not None:
        backend = "TkAgg"
    else:
        return matplotlib.get_backend()
    matplotlib.use(backend, force=True)
    return backend


# --------------------------------------------------------------------------- #
# calibration file helpers
# --------------------------------------------------------------------------- #
def cal_file_range(path):
    """Return ``(f_min, f_max, n_points)`` of a pynanovna ``.cal`` file."""
    freqs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            try:
                freqs.append(float(line.split()[0]))
            except (ValueError, IndexError):
                continue
    if not freqs:
        raise ValueError(f"No calibration points found in {path}")
    return min(freqs), max(freqs), len(freqs)


def pick_calibration(start, stop, cal_dir=CAL_DIR):
    """Newest calibration file in `cal_dir` whose range covers [start, stop]."""
    candidates = []
    for path in glob.glob(os.path.join(cal_dir, "*.cal")):
        try:
            f_lo, f_hi, _ = cal_file_range(path)
        except (ValueError, OSError):
            continue
        if f_lo <= start and f_hi >= stop:
            candidates.append((os.path.getmtime(path), path))
    if not candidates:
        raise FileNotFoundError(
            f"No .cal file in {cal_dir} covers {start/1e6:.3f}-{stop/1e6:.3f} MHz. "
            "Run calibration_061620226.py for this range, or pass --cal explicitly."
        )
    return max(candidates)[1]


def snap_points(points, valid):
    """Snap a requested point count onto the closest value the VNA accepts."""
    if not valid or points in valid:
        return points
    best = min(valid, key=lambda v: abs(v - points))
    print(f">>> {points} points not supported by this VNA, using {best}.")
    return best


# --------------------------------------------------------------------------- #
# small analysis helpers used for the live readout
# --------------------------------------------------------------------------- #
def dB(z):
    return 20.0 * np.log10(np.maximum(np.abs(z), 1e-12))


def dip_marker(freq, mag_db):
    """Locate a resonance dip and roughly estimate its loaded Q.

    The Q estimate is the half-depth width of the dip in linear magnitude,
    ``Ql ~ f0 / df``.  It is a tuning indicator only - use the resonator_tools
    fits in ``VNA_utils`` / ``GUI_fit_S11.py`` for a real number.
    """
    i0 = int(np.argmin(mag_db))
    f0 = freq[i0]
    depth = float(np.percentile(mag_db, 90) - mag_db[i0])
    ql = None
    if depth > 1.0 and 0 < i0 < len(freq) - 1:
        lin = 10.0 ** (mag_db / 20.0)
        base = float(np.percentile(lin, 90))
        half = 0.5 * (base + lin[i0])
        left = np.where(lin[:i0] >= half)[0]
        right = np.where(lin[i0:] >= half)[0]
        if len(left) and len(right):
            f_lo = freq[left[-1]]
            f_hi = freq[i0 + right[0]]
            if f_hi > f_lo:
                ql = f0 / (f_hi - f_lo)
    return i0, f0, depth, ql


def s11_mag_model(f, f0, ql, m, a):
    """|S11| of a one-port (reflection) resonator, magnitude only.

    ``m`` is the normalised depth ``|S11(f0)|/a = |1 - 2*Ql/Qc|``.  The
    magnitude line shape is *exactly* degenerate between the under-coupled
    branch (2Ql/Qc = 1 - m) and the over-coupled one (2Ql/Qc = 1 + m), since
    both give the same ``|1 - 2Ql/Qc|``.  That is why the branch has to be
    assumed rather than fitted - see :func:`q_from_fit`.
    """
    y = 2.0 * ql * (f - f0) / f0
    return a * np.sqrt(m * m + y * y) / np.sqrt(1.0 + y * y)


def fit_s11_magnitude(freq, mag_lin, f0_guess, ql_guess, span_linewidths=15.0):
    """Least-squares fit of the magnitude line shape.

    Returns ``(f0, Ql, m, a)`` or None if there is no usable dip.  Only the
    magnitude is used; the phase is ignored.
    """
    if ql_guess is None or ql_guess <= 0:
        return None
    base = float(np.percentile(mag_lin, 90))
    if base <= 0:
        return None
    m_guess = float(np.clip(mag_lin.min() / base, 0.0, 1.0))
    mask = np.abs(freq - f0_guess) <= span_linewidths * (f0_guess / ql_guess)
    if mask.sum() < 8:
        mask = np.ones(len(freq), dtype=bool)
    f, y = freq[mask], mag_lin[mask]
    try:
        popt, _ = curve_fit(
            s11_mag_model, f, y,
            p0=[f0_guess, ql_guess, m_guess, base],
            bounds=([f.min(), 1.0, 0.0, 1e-9], [f.max(), 1e9, 1.0, 10.0 * base]),
            maxfev=4000,
        )
    except Exception:
        return None
    return tuple(float(v) for v in popt)


def q_from_fit(ql, m, coupling="under"):
    """Qc and Qi from the fitted loaded Q and normalised depth ``m``.

    ``1/Ql = 1/Qi + 1/Qc`` with ``2Ql/Qc = 1 - m`` (under-coupled) or
    ``1 + m`` (over-coupled).  Magnitude data cannot distinguish the two, so
    the caller picks the branch.
    """
    x = (1.0 - m) if coupling == "under" else (1.0 + m)
    if x <= 1e-6:
        return None, None
    qc = 2.0 * ql / x
    qi = None if qc <= ql else ql * qc / (qc - ql)
    return qc, qi


def fit_summary(fit, f0_rough, ql_rough, depth, coupling):
    """dict of the live fit for saving (vna_record meta.json / the ARTIQ datasets)."""
    out = {"f0_rough_Hz": float(f0_rough), "Ql_rough": ql_rough, "depth_dB": float(depth),
           "coupling_branch": coupling,
           "method": "|S11| magnitude fit (live_sparam.fit_s11_magnitude); Qc/Qi need the assumed branch"}
    if fit is not None:
        f0, ql, m, amp = fit
        qc, qi = q_from_fit(ql, m, coupling)
        out.update({"f0_Hz": f0, "Ql": ql, "Qc": qc, "Qi": qi, "m": m, "amp": amp})
    else:
        out.update({"f0_Hz": None, "Ql": None, "Qc": None, "Qi": None})
    return out


def console_choices(snap, instrument=None):
    """Terminal fallback of the Save dialog (no Qt backend)."""
    from edes.modules.VNA import vna_record as R
    opts = R.load_options()
    last = opts["last"]
    names = [n for n, _, _ in R.list_components()]

    def pick(label, items, default):
        print(f"{label}:  " + "  ".join(f"[{i}] {x}" for i, x in enumerate(items)) + "   (or type a new one)")
        a = input(f"  > [{default or ''}] ").strip()
        if not a:
            return default
        return items[int(a)] if a.isdigit() and int(a) < len(items) else a

    inst = pick("Instrument", names, instrument or last.get("instrument"))
    if inst and inst not in names:
        R.new_component(inst, input(f"  kind of the new instrument {R.KINDS} > ").strip() or "other")
    hot = pick("Hot end", opts["hot_end"], last.get("hot_end"))
    target = None
    if hot and hot.lower() != "open":
        target = input(f"  connected to (component JSON / folder) [{last.get('hot_end_target') or ''}] > "
                       ).strip() or last.get("hot_end_target")
    return {
        "instrument": inst,
        "params": [p.strip() for p in (input(f"Measured [{','.join(snap['params_shown'])}] > ").strip()
                                       or ",".join(snap["params_shown"])).split(",") if p.strip()],
        "port_coupling": pick("Port coupling", opts["port_coupling"], last.get("port_coupling")),
        "hot_end": hot, "hot_end_target": target,
        "conditions": input(f"Conditions [{last.get('conditions') or ''}] > ").strip() or last.get("conditions", ""),
        "notes": input("Notes > ").strip(),
        "update_measured": bool((snap.get("fit") or {}).get("f0_Hz")),
    }


def fmt_q(q):
    if q is None or not np.isfinite(q):
        return "     n/a"
    return f"{q:8.2e}" if q >= 1e5 else f"{q:8.1f}"


def draw_smith_grid(ax, color="0.82", lw=0.8):
    """Draw a Smith chart grid (constant-R circles and constant-X arcs)."""
    from matplotlib.patches import Circle

    boundary = Circle((0.0, 0.0), 1.0, fill=False, color="0.55", lw=1.2, zorder=2)
    ax.add_patch(boundary)
    for r in (0.2, 0.5, 1.0, 2.0, 5.0):
        circ = Circle((r / (1.0 + r), 0.0), 1.0 / (1.0 + r), fill=False,
                      color=color, lw=lw, zorder=0)
        ax.add_patch(circ)
        circ.set_clip_path(boundary)
    for x in (0.2, 0.5, 1.0, 2.0, 5.0):
        for sign in (1.0, -1.0):
            arc = Circle((1.0, sign / x), 1.0 / x, fill=False, color=color, lw=lw, zorder=0)
            ax.add_patch(arc)
            arc.set_clip_path(boundary)
    ax.plot([-1.0, 1.0], [0.0, 0.0], color=color, lw=lw, zorder=0)
    for xpos, txt, ha in ((-1.0, "0", "left"), (0.0, "1", "center"), (1.0, "inf", "right")):
        ax.text(xpos, -0.06, txt, color="0.45", fontsize=9, ha=ha, va="top")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# --------------------------------------------------------------------------- #
# the live viewer
# --------------------------------------------------------------------------- #
class LiveSparam:
    """Stream calibrated S11/S21 from a NanoVNA into a live plot."""

    def __init__(
        self,
        start,
        stop,
        points=301,
        cal=None,
        avg=1,
        save_dir=".",
        name="live",
        show=("S11", "S21"),
        ylim=None,
        ylim_phase=None,
        coupling="under",
        vna_index=0,
        instrument=None,
    ):
        self.start = float(start)
        self.stop = float(stop)
        self.avg = max(1, int(avg))
        self.ylim = tuple(sorted(float(v) for v in ylim)) if ylim else None
        self.ylim_phase = tuple(sorted(float(v) for v in ylim_phase)) if ylim_phase else None
        if coupling not in ("under", "over"):
            raise ValueError("coupling must be 'under' or 'over'")
        self.coupling = coupling
        self.save_dir = save_dir
        self.name = name
        self.show = tuple(s.upper() for s in show)

        import pynanovna   # lazy: the dashboard applet (artiq env) imports the helpers below without it

        self.vna = pynanovna.VNA(vna_index=vna_index, logging_level="critical")
        # pynanovna returns a half-built object (no .vna) when it finds nothing,
        # so check its own flag first or is_connected() raises AttributeError.
        if not getattr(self.vna, "connected", False) or not self.vna.is_connected():
            raise RuntimeError(
                "No NanoVNA found. Check that it is plugged in, powered on, and "
                "not held open by another python session or NanoVNA-Saver."
            )

        self.points = snap_points(int(points), getattr(self.vna.vna, "valid_datapoints", ()))

        self.cal_path = cal or pick_calibration(self.start, self.stop)
        self.cal_lo, self.cal_hi, self.cal_points = cal_file_range(self.cal_path)
        self.vna.load_calibration(self.cal_path)
        self._wrap_raw_capture()
        print(
            f">>> Calibration: {os.path.basename(self.cal_path)}  "
            f"({self.cal_lo/1e6:.3f}-{self.cal_hi/1e6:.3f} MHz, {self.cal_points} pts)"
        )
        self._check_cal_range()

        self.instrument = instrument
        self.vna_index = vna_index
        self._last_raw = (None, None)
        self._last_fit = {}
        self.buffer = deque(maxlen=self.avg)
        self.freq = None
        self.s11 = None
        self.s21 = None
        self.ref = None  # (freq, s11, s21) held reference trace
        self._pending_sweep = None
        self._closed = False
        self._last_update = None
        self._rate = float("nan")

    def _wrap_raw_capture(self):
        """Keep the uncorrected sweep next to the corrected one: pynanovna corrects inside stream(), so its
        _apply_calibration is wrapped to remember its input (saved as raw_*_sweeps)."""
        orig = getattr(self.vna, "_apply_calibration", None)
        if orig is None or getattr(orig, "_edes_raw", False):
            return

        def wrapped(raw_s11, raw_s21, frequencies):
            self._last_raw = (np.array(raw_s11, dtype=complex), np.array(raw_s21, dtype=complex))
            return orig(raw_s11, raw_s21, frequencies)

        wrapped._edes_raw = True
        self.vna._apply_calibration = wrapped

    # -- sweep handling ---------------------------------------------------- #
    def _check_cal_range(self):
        if self.start < self.cal_lo or self.stop > self.cal_hi:
            print(
                f"!!! WARNING: sweep {self.start/1e6:.3f}-{self.stop/1e6:.3f} MHz "
                f"is outside the calibrated range "
                f"{self.cal_lo/1e6:.3f}-{self.cal_hi/1e6:.3f} MHz. "
                "Points outside that range are corrected with the edge values of "
                "the calibration and are NOT trustworthy."
            )

    def _apply_sweep(self):
        self.vna.set_sweep(self.start, self.stop, self.points)
        self.buffer.clear()
        self._check_cal_range()

    def set_sweep(self, start, stop, points=None):
        """Request a new sweep range; applied at the end of the current sweep."""
        self._pending_sweep = (float(start), float(stop), int(points or self.points))

    def _retune(self, center, span):
        span = float(np.clip(span, 1e4, 3e9))
        lo, hi = center - span / 2, center + span / 2
        if lo < 1e4:
            lo, hi = 1e4, 1e4 + span
        self.set_sweep(lo, hi)

    # -- figure ------------------------------------------------------------ #
    def _build_figure(self):
        big_plt_font()
        # Free up the keys we bind below from matplotlib's default shortcuts.
        for key in ("keymap.save", "keymap.home", "keymap.fullscreen", "keymap.xscale",
                    "keymap.yscale", "keymap.back", "keymap.forward", "keymap.zoom"):
            matplotlib.rcParams[key] = []

        self.fig = plt.figure(figsize=(15, 8))
        gs = self.fig.add_gridspec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1])
        self.ax_mag = self.fig.add_subplot(gs[0, 0])
        self.ax_phase = self.fig.add_subplot(gs[1, 0], sharex=self.ax_mag)
        self.ax_polar = self.fig.add_subplot(gs[:, 1])

        self.lines = {}
        self.ref_lines = {}
        colors = {"S11": "C0", "S21": "C1"}
        for s in self.show:
            (self.lines[f"mag_{s}"],) = self.ax_mag.plot([], [], color=colors[s], lw=TRACE_LW, label=s)
            (self.lines[f"ph_{s}"],) = self.ax_phase.plot([], [], color=colors[s], lw=TRACE_LW, label=s)
            (self.ref_lines[f"mag_{s}"],) = self.ax_mag.plot(
                [], [], color=colors[s], lw=TRACE_LW, ls="--", alpha=0.5
            )
            (self.ref_lines[f"ph_{s}"],) = self.ax_phase.plot(
                [], [], color=colors[s], lw=TRACE_LW, ls="--", alpha=0.5
            )
        (self.marker,) = self.ax_mag.plot([], [], "v", color="k", ms=8)
        (self.fit_line,) = self.ax_mag.plot(
            [], [], color="k", lw=1.0, ls="--", alpha=0.75,
            label="|S11| fit" if "S11" in self.show else None,
        )

        self.ax_mag.set_ylabel("|S| (dB)")
        self.ax_mag.grid(True)
        self.ax_mag.legend(loc="lower right", fontsize=11)
        self.ax_phase.set_xlabel("Frequency (MHz)")
        self.ax_phase.set_ylabel("arg(S) (deg)")
        self.ax_phase.grid(True)

        # Smith chart view of S11.
        draw_smith_grid(self.ax_polar)
        (self.lines["polar"],) = self.ax_polar.plot([], [], color="C0", lw=TRACE_LW, zorder=3)
        (self.ref_lines["polar"],) = self.ax_polar.plot(
            [], [], color="C0", lw=TRACE_LW, ls="--", alpha=0.5, zorder=3
        )
        (self.polar_marker,) = self.ax_polar.plot([], [], "o", color="k", ms=6, zorder=4)
        self.ax_polar.set_title("S11, Smith chart", fontsize=12)

        self.status = self.fig.text(0.01, 0.99, "", fontsize=11, va="top", family="monospace")
        self.fig.text(
            0.01, 0.005,
            f"cal: {os.path.basename(self.cal_path)}   |   keys:  s save (RID)   w quick csv   h hold ref   c clear ref   "
            "r reset avg   a autoscale   l fixed ylim   p phase unwrap   k coupling   "
            "f centre   z/x zoom   left/right shift   q quit",
            fontsize=10, va="bottom", color="0.35",
        )
        self.fig.tight_layout(rect=(0, 0.03, 1, 0.91))
        from matplotlib.widgets import Button
        self.save_button = Button(self.fig.add_axes([0.905, 0.935, 0.085, 0.05]), "Save",
                                  color="#d9ead3", hovercolor="#b6d7a8")
        self.save_button.on_clicked(lambda _evt: self.save_record())

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", lambda _evt: setattr(self, "_closed", True))
        # Autoscale is one-shot: it fires on the next redraw and then leaves the
        # limits alone, so a fixed range (or a toolbar zoom) is never clobbered.
        self._autoscale = True
        self._autoscale_force = False  # set by the 'a' key: overrides fixed limits
        self._unwrap = True
        self._apply_ylim()

    def _on_key(self, event):
        key = event.key
        if key == "q":
            self._closed = True
            plt.close(self.fig)
        elif key == "s":
            self.save_record()
        elif key == "w":
            self.save()
        elif key == "h" and self.freq is not None:
            self.ref = (self.freq.copy(), self.s11.copy(), self.s21.copy())
            print(">>> Reference trace held.")
        elif key == "c":
            self.ref = None
            for line in self.ref_lines.values():
                line.set_data([], [])
            print(">>> Reference trace cleared.")
        elif key == "r":
            self.buffer.clear()
            print(">>> Averaging buffer reset.")
        elif key == "a":
            self._autoscale = True
            self._autoscale_force = True
        elif key == "l":
            if self.ylim or self.ylim_phase:
                self._apply_ylim()
                self.fig.canvas.draw_idle()
            else:
                print("!!! No fixed limits configured (use --ylim / set_ylim).")
        elif key == "k":
            self.coupling = "over" if self.coupling == "under" else "under"
            print(f">>> Assuming {self.coupling}-coupled resonator for Qc / Qi.")
        elif key == "p":
            self._unwrap = not self._unwrap
            self._autoscale = True
        elif key in ("f", "z", "x", "left", "right") and self.freq is not None:
            span = self.stop - self.start
            _, f0, _, _ = dip_marker(self.freq, dB(self.s11))
            if key == "f":
                self._retune(f0, span)
            elif key == "z":
                self._retune(f0, span / 2)
            elif key == "x":
                self._retune((self.start + self.stop) / 2, span * 2)
            elif key == "left":
                self._retune((self.start + self.stop) / 2 - 0.1 * span, span)
            elif key == "right":
                self._retune((self.start + self.stop) / 2 + 0.1 * span, span)

    # -- drawing ----------------------------------------------------------- #
    def _apply_ylim(self):
        """Pin the axes to the configured fixed limits, if any."""
        if self.ylim:
            self.ax_mag.set_ylim(*self.ylim)
        if self.ylim_phase:
            self.ax_phase.set_ylim(*self.ylim_phase)

    def set_ylim(self, low=None, high=None, phase=None):
        """Fix the |S| axis to [low, high] dB (and optionally the phase axis).

        Call with no arguments to release the axes back to autoscaling.
        """
        self.ylim = None if low is None or high is None else tuple(sorted((float(low), float(high))))
        if phase is not None:
            self.ylim_phase = tuple(sorted(float(v) for v in phase))
        if self.ylim is None and self.ylim_phase is None:
            self._autoscale = True
        else:
            self._apply_ylim()

    def _phase(self, z):
        ang = np.angle(z)
        return np.degrees(np.unwrap(ang) if self._unwrap else ang)

    def _redraw(self):
        f_mhz = self.freq / 1e6
        data = {"S11": self.s11, "S21": self.s21}
        for s in self.show:
            self.lines[f"mag_{s}"].set_data(f_mhz, dB(data[s]))
            self.lines[f"ph_{s}"].set_data(f_mhz, self._phase(data[s]))
        self.lines["polar"].set_data(self.s11.real, self.s11.imag)

        if self.ref is not None:
            ref_f, ref_s11, ref_s21 = self.ref
            ref_data = {"S11": ref_s11, "S21": ref_s21}
            for s in self.show:
                self.ref_lines[f"mag_{s}"].set_data(ref_f / 1e6, dB(ref_data[s]))
                self.ref_lines[f"ph_{s}"].set_data(ref_f / 1e6, self._phase(ref_data[s]))
            self.ref_lines["polar"].set_data(ref_s11.real, ref_s11.imag)

        mag11 = dB(self.s11)
        i0, f0_rough, depth, ql_rough = dip_marker(self.freq, mag11)
        self.marker.set_data([f0_rough / 1e6], [mag11[i0]])
        self.polar_marker.set_data([self.s11.real[i0]], [self.s11.imag[i0]])

        fit = fit_s11_magnitude(self.freq, np.abs(self.s11), f0_rough, ql_rough)
        if fit is not None:
            f0, ql, m, _amp = fit
            qc, qi = q_from_fit(ql, m, self.coupling)
            self.fit_line.set_data(f_mhz, dB(s11_mag_model(self.freq, *fit)))
        else:
            f0, ql, qc, qi = f0_rough, ql_rough, None, None
            self.fit_line.set_data([], [])
        self._last_fit = fit_summary(fit, f0_rough, ql_rough, depth, self.coupling)

        self.ax_mag.set_xlim(f_mhz[0], f_mhz[-1])
        if self._autoscale:
            for ax, fixed in ((self.ax_mag, self.ylim), (self.ax_phase, self.ylim_phase)):
                if self._autoscale_force or not fixed:
                    # set_ylim() latches autoscaling off, so re-arm it first.
                    ax.set_autoscaley_on(True)
                    ax.relim()
                    ax.autoscale_view(scalex=False)
            self._autoscale = False
            self._autoscale_force = False

        if fit is not None:
            q_txt = (f"Ql = {fmt_q(ql)}   Qc = {fmt_q(qc)}   Qi = {fmt_q(qi)}"
                     f"   [magnitude fit, {self.coupling}-coupled assumed, 'k' toggles]")
        else:
            q_txt = f"Ql~ {fmt_q(ql_rough)}   Qc, Qi: no usable dip to fit"
        self.status.set_text(
            f"f0 = {f0/1e6:10.4f} MHz   depth = {depth:6.2f} dB\n"
            f"{q_txt}\n"
            f"sweep {self.start/1e6:.3f}-{self.stop/1e6:.3f} MHz, {self.points} pts   "
            f"avg {len(self.buffer)}/{self.avg}   {self._rate:.2f} sweep/s"
        )

    # -- saving ------------------------------------------------------------ #
    def snapshot(self):
        """Everything vna_record needs, frozen at the moment Save is clicked."""
        if self.freq is None:
            return None
        sweeps = list(self.buffer)
        raw_ok = all(b[2] is not None and len(b[2]) == len(self.freq) for b in sweeps)
        try:
            info = self.vna.info()
        except Exception:
            info = None
        return {
            "freq": self.freq.copy(), "s11": self.s11.copy(), "s21": self.s21.copy(),
            "s11_sweeps": np.array([b[0] for b in sweeps]), "s21_sweeps": np.array([b[1] for b in sweeps]),
            "raw_s11_sweeps": np.array([b[2] for b in sweeps]) if raw_ok else None,
            "raw_s21_sweeps": np.array([b[3] for b in sweeps]) if raw_ok else None,
            "start": self.start, "stop": self.stop, "points": self.points,
            "averages": len(sweeps), "avg_requested": self.avg,
            "cal_path": os.path.abspath(self.cal_path), "cal_lo": self.cal_lo, "cal_hi": self.cal_hi,
            "cal_points": self.cal_points, "fit": dict(self._last_fit), "params_shown": list(self.show),
            "vna_info": info, "source": "live_sparam.py (vna_index %d)" % self.vna_index,
        }

    def save_record(self, choices=None):
        """Save button: ask what was measured (dialog), then data folder + ARTIQ run + instrument JSON.
        ``choices`` (dict as vna_save_dialog.SaveDialog.choices) skips the dialog. Returns the record result."""
        snap = self.snapshot()
        if snap is None:
            print("!!! Nothing to save yet.")
            return None
        from edes.modules.VNA import vna_record
        if choices is not None:
            return vna_record.record(snap, choices)
        if "qt" in matplotlib.get_backend().lower():
            from edes.modules.VNA import vna_save_dialog
            parent = None
            try:
                parent = self.fig.canvas.manager.window
            except AttributeError:
                pass
            return vna_save_dialog.ask_and_record(snap, parent, self.instrument)
        return vna_record.record(snap, console_choices(snap, self.instrument))

    def save(self, filename=None):
        """Write the current averaged trace to CSV (+ a .json metadata sidecar)."""
        if self.freq is None:
            print("!!! Nothing to save yet.")
            return None
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = filename or f"{self.name}_{stamp}.csv"
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, filename)
        pd.DataFrame({"S11": self.s11, "S21": self.s21, "freq": self.freq}).to_csv(path, index=False)
        meta = {
            "timestamp": stamp,
            "start_Hz": self.start,
            "stop_Hz": self.stop,
            "points": self.points,
            "averages": len(self.buffer),
            "calibration_file": os.path.abspath(self.cal_path),
            "calibration_range_Hz": [self.cal_lo, self.cal_hi],
            "calibration_points": self.cal_points,
        }
        with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        print(f">>> Saved {path}")
        return path

    # -- main loop --------------------------------------------------------- #
    def run(self):
        plt.ion()
        self._build_figure()
        self._apply_sweep()
        self.fig.show()
        try:
            while not self._closed:
                stream = self.vna.stream()
                try:
                    for s11, s21, freq in stream:
                        if self._closed:
                            break
                        self._ingest(np.asarray(s11), np.asarray(s21), np.asarray(freq, dtype=float))
                        self._redraw()
                        self.fig.canvas.draw_idle()
                        self.fig.canvas.flush_events()
                        plt.pause(0.001)
                        if self._pending_sweep is not None:
                            break
                finally:
                    stream.close()
                if self._pending_sweep is not None:
                    self.start, self.stop, self.points = self._pending_sweep
                    self._pending_sweep = None
                    self._apply_sweep()
                elif not self._closed:
                    # stream() swallows link errors and returns; retry the link.
                    print("!!! Data stream stopped, restarting in 1 s ...")
                    time.sleep(1)
                    self._apply_sweep()
        except KeyboardInterrupt:
            print(">>> Interrupted.")
        finally:
            self.close()

    def _ingest(self, s11, s21, freq):
        if self.freq is None or len(freq) != len(self.freq) or not np.allclose(freq, self.freq):
            self.buffer.clear()
            self.freq = freq
        raw11, raw21 = self._last_raw
        self._last_raw = (None, None)
        self.buffer.append((s11, s21, raw11, raw21))
        # Coherent (complex) average over the last `avg` sweeps.
        self.s11 = np.mean([b[0] for b in self.buffer], axis=0)
        self.s21 = np.mean([b[1] for b in self.buffer], axis=0)
        now = time.time()
        if self._last_update is not None:
            dt = now - self._last_update
            if dt > 0:
                self._rate = 1.0 / dt
        self._last_update = now

    def close(self):
        self._closed = True
        try:
            self.vna.kill()
        except Exception:
            pass


def live_sparam(start, stop, points=301, cal=None, avg=1, save_dir=".", name="live",
                show=("S11", "S21"), ylim=None, ylim_phase=None, coupling="under",
                vna_index=0, instrument=None):
    """Open the live viewer and block until the window is closed.

    Frequencies are in Hz.  Returns the :class:`LiveSparam` object, whose
    ``.freq``/``.s11``/``.s21`` hold the last averaged trace.
    """
    live = LiveSparam(start, stop, points=points, cal=cal, avg=avg, save_dir=save_dir,
                      name=name, show=show, ylim=ylim, ylim_phase=ylim_phase,
                      coupling=coupling, vna_index=vna_index, instrument=instrument)
    live.run()
    return live


def main():
    parser = argparse.ArgumentParser(
        description="Live calibrated S-parameter display for the NanoVNA. "
                    "The calibration is applied on the computer, so the NanoVNA "
                    "itself does not need to be calibrated.",
    )
    parser.add_argument("--start", type=float, required=True, help="start frequency in MHz")
    parser.add_argument("--stop", type=float, required=True, help="stop frequency in MHz")
    parser.add_argument("--points", type=int, default=301, help="sweep points (snapped to a supported value)")
    parser.add_argument("--cal", default=None,
                        help="calibration .cal file (default: newest one in calibration_files/ covering the range)")
    parser.add_argument("--avg", type=int, default=1, help="number of sweeps to coherently average")
    parser.add_argument("--save-dir", default=".", help="directory for traces saved with 's'")
    parser.add_argument("--name", default="live", help="filename prefix for saved traces")
    parser.add_argument("--params", default="S11,S21", help="traces to show, e.g. 'S11' or 'S11,S21'")
    parser.add_argument("--ylim", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                        help="fix the |S| axis to these dB limits, e.g. --ylim -30 0 (default: autoscale once)")
    parser.add_argument("--ylim-phase", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                        help="fix the phase axis to these limits in degrees")
    parser.add_argument("--coupling", choices=("under", "over"), default="under",
                        help="coupling branch assumed when turning the fitted Ql and depth into "
                             "Qc and Qi; magnitude data cannot tell the two apart (default: under)")
    parser.add_argument("--vna-index", type=int, default=0, help="which NanoVNA to use if several are connected")
    parser.add_argument("--instrument", default=None,
                        help="instrument preselected in the Save dialog (setup_configs/components/<name>.json)")
    args = parser.parse_args()

    print(f">>> Plotting backend: {use_interactive_backend()}")
    live_sparam(
        args.start * 1e6,
        args.stop * 1e6,
        points=args.points,
        cal=args.cal,
        avg=args.avg,
        save_dir=args.save_dir,
        name=args.name,
        show=[p.strip() for p in args.params.split(",") if p.strip()],
        ylim=args.ylim,
        ylim_phase=args.ylim_phase,
        coupling=args.coupling,
        vna_index=args.vna_index,
        instrument=args.instrument,
    )


if __name__ == "__main__":
    main()
