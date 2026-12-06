#!/usr/bin/env python3
"""
rfsoc_spectrum.py
=================
Frequency-domain view of the RFSoC DDR4 I/Q captures, mapped back to RF.

The DDR4 file holds a COMPLEX baseband stream: ``iq[:, 0]`` = I, ``iq[:, 1]``
= Q, sampled at ``fs`` (``fs_msps`` in the .npz, else ``F_OUT_MHZ`` =
552.96 Msps), after the RF was down-converted with an LO at
``rfsoc_read_freq`` / config ``read_freq`` = 175.7 MHz on this bench. Because
the stream is complex, the two sidebands are NOT folded on top of each other —
the spectrum runs over the full ``[LO - fs/2, LO + fs/2]`` and every bin maps
back to a unique RF frequency::

    f_RF = LO + sideband * f_baseband        (sideband = -1 by default:
                                              the readout's DDC is conjugated,
                                              I - jQ, so +1 mirrors the
                                              spectrum about the LO)

Usage — ONE call does everything (paste this into a notebook cell)::

    import sys
    sys.path.insert(0, "/home/electron/edes/edes/experiments/analysis")
    import rfsoc_spectrum as S

    out = S.analyze(11345,                    # RID (or .h5 path, or a list)
                    band_mhz=(175.3, 175.5),  # band to keep; omit -> spectrum only
                    rbw_khz=10,               # resolution bandwidth
                    span_mhz=4,               # plotted span around the LO
                    time_unit="ms")

It draws the RF spectrum with the band shaded, then the band-filtered
``|v(t)|``, prints a summary (peak / floor per capture, in-band rms and peak),
and returns the figures and the data:
``out["spectra"][0]["f"], ["p"]`` and ``out["traces"][0]["t"], ["mean"]``.
``save="~/plots"`` also writes the PNGs. Further examples are in
:func:`analyze`'s docstring.

The pieces are callable on their own too::

    S.plot_rf_spectrum([11344, 11345], noise=11338, events=[1],
                       rbw_khz=20, span_mhz=10, band_mhz=(175.3, 175.5))
    S.plot_band_filtered(11345, band_mhz=(175.3, 175.5), time_unit="ms")

A level that MOVES during the capture — a gated drive, a spur that changes
state, a slow drift — is exactly what an averaged spectrum destroys, so there
is a heatmap that keeps the time axis instead::

    S.plot_spectrogram(11333, events=[1, 8], rbw_khz=50, nframes=300,
                       center_mhz=352, span_mhz=1.5, sideband=-1,
                       time_unit="ms", tlim=(0, 10), pulse=True)

``nframes`` sets the time resolution and ``rbw_khz`` the frequency one (they
trade off through the record length), ``navg=`` caps the samples read per
frame, and ``relative="median"`` subtracts each frequency's own time-median so
that only what CHANGED during the capture is left — the view for a trend.
:func:`spectrogram` returns the same thing as an array.

The same frames read as CURVES rather than as a fill — one spectrum per frame,
coloured by when it was taken — which is what you want once the heatmap has
shown you where to look, because a curve has a dB axis and a heatmap only has a
colour::

    S.plot_spectra_vs_time(11333, events=[1, 8], rbw_khz=20, nframes=160,
                           navg=16, center_mhz=175.4, span_mhz=3.4,
                           sideband=-1, time_unit="ms", phase="on")

``phase="on"``/``"off"`` keeps only the frames inside a drive-on (or -off)
span, so a gated run does not interleave two different spectra along one colour
ramp, and ``offset_db=-4`` fans the curves down the page as a stacked
waterfall.

The electrons themselves — number, temperature, frequency and quality factor —
as a function of time, from a windowed FFT of each capture fitted with the
hot-electron circuit model against a background run::

    out = S.fit_circuit_model(11526, noise=11567, t_window=0.5, n_windows=30,
                              time_unit="ms", rbw_khz=5, span_mhz=20)
    out["t_start"], out["Qe"], out["Qe_err"], out["n"], out["Te"], out["fz_MHz"]

Analysing only part of the capture: ``tlim`` takes one window or several. With
several, every window is transformed with the same ``nperseg`` and their
segments are POOLED into one average, so the gaps contribute nothing and
introduce no edge artefact \u2014 the way to get a spectrum of, say, only the
drive-off gaps::

    gaps = [(1.5 * k + 1.0, 1.5 * k + 1.5) for k in range(40)]   # ms
    S.analyze(11361, tlim=gaps, time_unit="ms", rbw_khz=10)
    S.windows_from_pulse(run, phase="off")      # the same list, from the config
    S.drive_windows(run, 1, 355.0, phase="off")  # ... or measured off the data,
                                                # which is the only safe one when
                                                # the board re-fires mid-record

Or straight from a shell — the same two figures, written as PNGs::

    python rfsoc_spectrum.py 11345 --rbw 10 --span 4 --band 175.3 175.5
    python rfsoc_spectrum.py 11344 11345 --noise 11338 --events 1 --span 6 --show
    python rfsoc_spectrum.py --help

Units: I/Q are raw ADC/DDC counts, so the y axes are dB relative to 1 count
unless a calibration offset is supplied (``dbm_offset=``, e.g. from a
cross-calibration against the spectrum analyser at the same frequency).
"""
from __future__ import annotations

import os

import numpy as np

import edes.experiments.analysis.sa_rfsoc_corr as C

LO_MHZ_DEFAULT = 175.7        # bench LO / RFSoC read_freq

# dB to ADD to 10*log10(counts**2) to get dBm at the RFSoC input. The DDC
# scaling, the digital gain and the whole receive chain sit between counts and
# an absolute power, so this cannot be known from the file alone: it is a
# one-off cross-calibration against the spectrum analyser. Until it is set the
# dBm axis is a relative scale with 0 dBm == 0 dB re 1 count, and the plots say
# so. Set it once per chain configuration::
#
#     import rfsoc_spectrum as S
#     S.DBM_CAL_DB = -37.4                      # if you already know it
#     S.set_dbm_calibration(peak_dbm=-52.0, peak_db_counts=-7.8)   # or derive it
DBM_CAL_DB = 0.0
# SSA cross-calibration 2026-11-27 (artiq one_time_tests/drive_lna_cal_20261127, run 4): on ADC 1 a tone of DDR4 IQ
# amplitude |A| counts is P = 20 log10(|A|/32768) + 23.0 dBm at the ADC input (+-0.1 dB, 250-400 MHz), i.e.
# DBM_CAL_DB = -67.3 dB. ADC 0 (the 174.5 MHz readout) is NOT measured yet, so the default above stays 0 (relative):
# for ADC 1 data use  S.DBM_CAL_DB = S.DBM_CAL_DB_ADC[1].  The nominal ADC_VPP scale of counts2_to_dbm / the nW
# traces (32768 counts = 1 V into 50 Ohm, +10 dBm) is 13 dB below this on ADC 1.
DBM_CAL_DB_ADC = {1: -67.3}
_ENBW = {"hann": 1.5, "hamming": 1.3628, "blackman": 1.7269,
         "blackmanharris": 2.0044, "flattop": 3.7702, "boxcar": 1.0}


# --------------------------------------------------------------------------- #
#  loading
# --------------------------------------------------------------------------- #
def _as_run(run):
    return run if C._is_run(run) else C.load_run(run)


def lo_hz(run, lo_mhz=None):
    """the down-conversion frequency for this run, in Hz.

    ``lo_mhz`` wins; otherwise the run's own metadata is used (``read_freq``
    from the RFSoC config, or ``rfsoc_read_freq`` / ``SSA_freq_center`` from
    the ARTIQ arguments), and only then the bench default 175.7 MHz."""
    if lo_mhz is not None:
        return float(lo_mhz) * 1e6
    cfg = (run["rfsoc"].get("rfsoc_status") or {}).get("config", {}) or {}
    for k in ("read_freq", "readout_freq", "adc_freq"):
        if cfg.get(k):
            return float(cfg[k]) * 1e6          # config is in MHz
    v = run["args"].get("rfsoc_read_freq")
    if v:
        return float(v) * 1e6
    v = run["args"].get("SSA_freq_center")
    if v:
        return float(v)                          # ARTIQ argument is in Hz
    return LO_MHZ_DEFAULT * 1e6


# --------------------------------------------------------------------------- #
#  scan parameters
# --------------------------------------------------------------------------- #
# FeedbackWithRFSoCTTLScans.SCAN_PARAMS (feedback_experiments_rfsoc_ttl.py):
# what a scan can sweep, with the units its GUI shows
SCAN_PARAMS = {"P_load": "dBm", "P_detect": "dBm", "Ex": "V/mm", "Ey": "V/mm",
               "Ez": "V/mm", "U2": "V/mm²"}
_SCANNED_CACHE = {}


def _expid_args(h5):
    import h5py
    import json
    with h5py.File(h5, "r") as f:
        return json.loads(f["expid"][()]).get("arguments", {})


def _scanned_names(parent, child_args):
    """which parameters scan RID ``parent`` actually swept.

    The scan's own .h5 says so (its ``<name>_scans`` arguments that are not
    ``NoScan`` — any of them, not just the ones in :data:`SCAN_PARAMS`, which
    only supplies the units), but it is only written when the scan ENDS. While it is still
    running, the point jobs already on disk stand in: whatever differs between
    the siblings carrying the same ``scan_parent_rid`` was scanned. With a
    single sibling nothing can differ yet, and every parameter is shown."""
    import glob
    parent = int(parent)
    if parent in _SCANNED_CACHE:
        return _SCANNED_CACHE[parent]
    try:
        a = _expid_args(C._find_h5(parent))
        names = [k[:-len("_scans")] for k, v in a.items()
                 if k.endswith("_scans") and isinstance(v, dict)
                 and v.get("ty", "NoScan") != "NoScan"]
        _SCANNED_CACHE[parent] = names
        return names
    except (FileNotFoundError, OSError, KeyError, ValueError):
        pass
    sibs = []
    for p in (parent // 1000, parent // 1000 + 1):     # point RIDs follow the scan's
        for h5 in glob.glob(f"{C.RESULTS_ROOT}/**/{p:06d}???-*.h5", recursive=True):
            try:
                a = _expid_args(h5)
            except (OSError, KeyError, ValueError):
                continue
            if a.get("scan_parent_rid") == parent:
                sibs.append(a)
    names = [k for k in SCAN_PARAMS
             if len({repr(s.get(k)) for s in sibs}) > 1]
    if not names:
        names = [k for k in SCAN_PARAMS if k in child_args]
    return names                    # not cached: more points may still arrive


def scan_params(run):
    """``{name: value}`` of the parameters a scan set for this run, in scan
    order; empty when the run is not a point of a ``...Scans`` experiment."""
    run = _as_run(run)
    a = run.get("args") or {}
    parent = a.get("scan_parent_rid")
    if parent is None:
        return {}
    return {k: a[k] for k in _scanned_names(parent, a) if k in a}


def scan_label(run):
    """``"P_load=6 dBm, Ex=1.2 V/mm"`` for a scan point, ``""`` otherwise."""
    return ", ".join(f"{k}={float(v):g} {SCAN_PARAMS.get(k, '')}".rstrip()
                     for k, v in scan_params(run).items())


def _label_scans(specs, label_scan):
    """put the scanned values on the figure: ONE scanned run -> the returned
    line for under the title; several -> each run's own label, so every panel
    title / legend entry names its own point. Background runs are left alone."""
    if not label_scan:
        return ""
    sig = [sp for sp in specs if not sp["noise"]]
    labs = {id(sp): scan_label(sp["run"]) for sp in sig}
    if len({sp["rid"] for sp in sig}) == 1:
        return labs[id(sig[0])] if sig else ""
    for sp in sig:
        if labs[id(sp)]:
            sp["label"] = f"{sp['label']} ({labs[id(sp)]})"
    return ""


def _with_scan(title, line):
    return f"{title}\n{line}" if line else title


def _sentence(s):
    s = str(s).strip()
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    return s if s[-1] in ".!?" else s + "."


def fig_caption(fig, num, lead, parts, fontsize=12, max_lines=None):
    """Journal-style caption UNDER the figure, no figure number: "**Lead.** part. part. ..." (wrapped to
    the figure width, left aligned). Uses ``fig.supxlabel`` so constrained layout makes room for
    it. The pieces are kept in ``fig._ft_caption`` = (num, lead, parts); calling again replaces the
    caption (e.g. ft_v2 adding sentences to ft_v1's figures). ``max_lines``: parts are dropped from the
    END (least important last) until the wrapped caption fits."""
    import textwrap
    parts = [p for p in parts if p]
    fig._ft_caption = (num, lead, list(parts))
    head = _sentence(lead)        # num: kept for callers, not printed (user 2026-11-24)
    nchar = max(40, int(fig.get_figwidth() * 72 * 0.96 / (0.53 * fontsize)))
    while True:
        body = " ".join(_sentence(p) for p in parts)
        lines = textwrap.fill(f"{head} {body}".strip(), nchar).split("\n")
        if max_lines is None or len(lines) <= max_lines or not parts:
            break
        parts = parts[:-1]
    if lines[0].startswith(head):     # bold "Lead." (mathtext; never split by the wrap)
        bold = "".join(c if c.isalnum() or c in ".,;()" else
                       "\\ " if c == " " else "\u2010" if c == "-" else "{:}" if c == ":" else
                       "\\" + c if c in "%#&_{}$" else c for c in head)
        lines[0] = f"$\\bf{{{bold}}}$" + lines[0][len(head):]
    fig.supxlabel("\n".join(lines), x=0.005, ha="left", fontsize=fontsize)
    return fig


def _short_label(rid, n_ev, multi_rid, background=False):
    """legend / row label: 'event 3', or 'RID 12663 ev 3' (+ ' bg') when several runs are shown"""
    if not multi_rid:
        return f"event {n_ev}"
    return f"RID {rid} ev {n_ev}" + (" bg" if background else "")


def _cli_tlim(vals):
    """``--tlim`` -> what the API wants: a flat list of numbers is one window
    when it is a pair, and several windows when it is several pairs."""
    if not vals:
        return None
    if len(vals) % 2:
        raise SystemExit(f"--tlim needs an even number of values (got {len(vals)})")
    return tuple(vals) if len(vals) == 2 else [tuple(vals[i:i + 2])
                                               for i in range(0, len(vals), 2)]


def _norm_windows(tlim):
    """``tlim`` -> a list of ``(t0, t1)`` pairs, or ``None``.

    One window may be given as a bare ``(t0, t1)``; several disjoint windows as
    ``[(a0, a1), (b0, b1), ...]``. ``None`` at either end of a window means "to
    that edge of the record", so ``(None, 2.0)`` is "everything up to 2".
    The two forms are told apart by whether the first element is itself a pair,
    which makes ``[(0, 1)]`` a one-window list and ``(0, 1)`` a single window."""
    if tlim is None:
        return None
    seq = list(tlim)
    if not seq:
        return None
    if isinstance(seq[0], (tuple, list, np.ndarray)):
        wins = [tuple(w) for w in seq]
    else:
        wins = [tuple(seq)]
    for w in wins:
        if len(w) != 2:
            raise ValueError(f"tlim window {w!r} is not a (t0, t1) pair")
    return wins


def _tlim_label(tlim, time_unit, max_windows=4):
    """``", t = 0–24 ms"`` (or several windows) for a title; ``""`` without
    ``tlim``. More than ``max_windows`` windows are summarised by their count
    and overall extent."""
    wins = _norm_windows(tlim)
    if not wins:
        return ""
    u = C._TIME_UNIT_LABEL.get(time_unit, time_unit)

    def _t(v, edge):
        return edge if v is None else f"{v:g}"
    if len(wins) > max_windows:
        a = [w[0] for w in wins if w[0] is not None]
        b = [w[1] for w in wins if w[1] is not None]
        return (f", {len(wins)} windows in t = {_t(min(a) if a else None, 'start')}"
                f"–{_t(max(b) if b else None, 'end')} {u}")
    return ", t = " + ", ".join(f"{_t(a, 'start')}–{_t(b, 'end')}"
                                for a, b in wins) + f" {u}"


def _stitch(parts):
    """concatenate per-window arrays with a NaN between them.

    The NaN is what makes a plotted line BREAK at a gap instead of drawing a
    straight segment across time that was never analysed — a fake trace that
    would otherwise look like real, quiet data."""
    if len(parts) == 1:
        return np.asarray(parts[0])
    out = []
    for i, a in enumerate(parts):
        if i:
            out.append(np.array([np.nan]))
        out.append(np.asarray(a, float))
    return np.concatenate(out)


def load_iq_windows(run, m, tlim=None, time_unit="us"):
    """``(zs, fs, t0s)``: one complex64 array per ``tlim`` window.

    ``tlim`` is a single ``(t0, t1)`` or a list of disjoint windows
    ``[(a0, a1), (b0, b1), ...]``, in ``time_unit``; ``None`` analyses the whole
    capture. The .npz is opened once and only the requested spans are turned
    into complex64, so pulling three 1 ms windows out of a 100 ms capture costs
    a thirtieth of the memory of loading it whole. Windows come back in the
    order given (they are NOT sorted or merged — overlapping ones would be
    counted twice, which is occasionally what you want), and ``t0s`` holds each
    one's start in seconds into the capture, so the pieces stay locatable on
    the original time axis after slicing."""
    p = os.path.join(run["rfsoc"]["fetch_dir"], m["npz"] if isinstance(m, dict) else m)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} — rerun with rfsoc_fetch='full'")
    d = np.load(p)
    iq = d["iq"]
    fs = float(d["fs_msps"]) * 1e6 if "fs_msps" in getattr(d, "files", []) \
        else C.F_OUT_MHZ * 1e6
    to_s = C._unit_scale(time_unit, "us") * 1e-6
    zs, t0s = [], []
    for w in (_norm_windows(tlim) or [(None, None)]):
        i0, i1 = 0, iq.shape[0]
        if w[0] is not None:
            i0 = max(0, int(float(w[0]) * to_s * fs))
        if w[1] is not None:
            i1 = min(i1, int(np.ceil(float(w[1]) * to_s * fs)))
        if i1 <= i0:
            raise ValueError(f"tlim window {w} selects no samples")
        # assign the parts instead of `I + 1j*Q`, which would build a complex128
        # temporary (double the memory) on a 55 M-sample record
        z = np.empty(i1 - i0, dtype=np.complex64)
        z.real = iq[i0:i1, 0]
        z.imag = iq[i0:i1, 1]
        zs.append(z)
        t0s.append(i0 / fs)
    return zs, fs, t0s


def load_iq(run, m, tlim=None, time_unit="us"):
    """``(z, fs, t0)`` for one capture: complex64 baseband, sample rate in Hz,
    and the time of the first returned sample (seconds into the capture).

    ``tlim`` crops the record to ``(t0, t1)`` in ``time_unit`` BEFORE anything
    else — worth using on the 100 ms / 55 M-sample captures when only a slice
    matters, since the FFT cost and the memory both scale with the length.
    For several disjoint windows use :func:`load_iq_windows`, which is what
    this one wraps."""
    wins = _norm_windows(tlim)
    if wins is not None and len(wins) > 1:
        raise ValueError("load_iq takes a single (t0, t1); use "
                         "load_iq_windows() for several windows")
    zs, fs, t0s = load_iq_windows(run, m, tlim=tlim, time_unit=time_unit)
    return zs[0], fs, t0s[0]


def trigger_time_s(run, m=None):
    """seconds from the first sample of a DDR4 record to the capture trigger
    (0 for older captures, ~10 ms for RIDs 12405-12435): see
    :func:`sa_rfsoc_corr.trigger_time_s`."""
    return C.trigger_time_s(_as_run(run), m)


def windows_from_pulse(run, phase="off", guard_us=0.0, time_unit="us",
                       offset_us=None, include_edges=False, tmax_us=None, m=None):
    """The pulse-ON or pulse-OFF spans of a run, ready to hand to ``tlim``.

    Building the gap list by hand for a 40-pulse train is tedious and easy to
    get wrong by one ``crossing_to_pulse_us``, so this reads the run's own
    ``rfsoc_pulse_spec`` and returns the spans in ``time_unit``, measured on
    the DDR4 capture axis (t=0 = the crossing) like every other time argument
    here::

        gaps = S.windows_from_pulse(run, phase="off", guard_us=20)
        S.analyze(run, tlim=gaps, time_unit="us", rbw_khz=10)

    The spans are measured from the capture TRIGGER — the first drive lands
    ``pulse_initial_delay_us`` after it, not ``crossing_to_pulse_us`` more.
    For older captures the trigger IS t=0 of the record; a DDR4-ring capture
    keeps a pre-trigger part first (RIDs 12405-12435: 10 ms), so the spans are
    shifted by :func:`trigger_time_s` of capture ``m`` (manifest entry or
    event number; default the run's first). ``offset_us=`` replaces that shift
    (absolute, in us) if a run needs it.

    ``guard_us`` trims that much off BOTH ends of every span. Use it: the
    switching edges are broadband and will otherwise smear across the spectrum
    you were trying to keep clean. ``phase="on"`` selects the drive bursts
    instead, ``include_edges`` adds the quiet run-in before the first pulse
    (and, with ``tmax_us``, the tail after the last one — left out by default
    because on a 100 ms capture that tail is longer than the whole train and
    would dominate the average).

    Only the ``const`` pulse shape has genuinely rectangular spans; for a ramp
    these are still the on/off intervals, but the drive is not flat inside them."""
    run = _as_run(run)
    spec = run["rfsoc"].get("rfsoc_pulse_spec")
    if not isinstance(spec, dict):
        raise ValueError("this run has no rfsoc_pulse_spec to build windows from")
    # The DDR4 record starts at the PULSE trigger, not at the crossing, so the
    # crossing->pulse latency must NOT be added here. Measured on the 355 MHz
    # line of RID 11168 and the 352 MHz line of RID 11333: the drive turns on
    # at 499.5 / 500.3 us against a pulse_initial_delay_us of 500.0, i.e. at
    # the programmed delay with no extra offset, while adding
    # crossing_to_pulse_us put every window 7.1 us late. ``offset_us=`` still
    # overrides for a run where the two clocks really are separated.
    off0 = trigger_time_s(run, m) * 1e6 if offset_us is None else float(offset_us)
    on = float(spec.get("pulse_on_us", spec.get("pulse_length_us", 0.0)) or 0.0)
    gap = float(spec.get("pulse_off_us", 0.0) or 0.0)
    reps = max(1, int(spec.get("pulse_repeats", 1) or 1))
    if on <= 0:
        raise ValueError("pulse_on_us / pulse_length_us is 0 — no pulse to gate on")
    start = off0 + float(spec.get("pulse_initial_delay_us", 0.0) or 0.0)
    ons, offs, t = [], [], start
    for r in range(reps):
        ons.append((t, t + on))
        t += on
        if gap > 0 and (r < reps - 1 or spec.get("pulse_count_trailing_off")):
            offs.append((t, t + gap))
            t += gap
    if include_edges:
        if start > 0:
            offs.insert(0, (0.0, start))
        if tmax_us is not None and float(tmax_us) > t:
            offs.append((t, float(tmax_us)))
    wins = ons if str(phase).lower().startswith("on") else offs
    if not wins:
        raise ValueError(f"no {phase!r} windows in this pulse spec "
                         f"(pulse_off_us={gap}, pulse_repeats={reps})")
    g, k = float(guard_us), C._unit_scale("us", time_unit)
    out = [((a + g) * k, (b - g) * k) for a, b in wins if b - a > 2 * g]
    if not out:
        raise ValueError(f"guard_us={guard_us} is wider than every {phase} span")
    if len(out) < len(wins):
        print(f"[windows] {len(wins) - len(out)} span(s) dropped: narrower "
              f"than 2*guard_us")
    return out


def _drive_envelope(run, m, f_bb, nb, half_width_hz=None):
    """``|drive|`` averaged in ``nb``-sample blocks, from one open of the .npz.

    Mixing by ``exp(-2j pi f_bb t)`` puts the drive at DC and the box-car mean
    over each block is then a one-tap low-pass whose sinc nulls sit at every
    multiple of ``fs/nb``: at nb = 1 us everything more than a few hundred kHz
    away — the electron band 179 MHz off, the f/2 spur, the noise floor — is
    down by tens of dB and what survives is the drive's own envelope. The
    phase ramp restarts in every block, which multiplies each block by a
    constant of unit modulus and so leaves ``|mean|`` untouched.

    ``half_width_hz`` given: a drive that hops or chirps over a band instead —
    each block is Fourier transformed and the envelope is the root of the
    power summed over every bin within ``half_width_hz`` of ``f_bb``."""
    p = os.path.join(run["rfsoc"]["fetch_dir"],
                     m["npz"] if isinstance(m, dict) else m)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} — rerun with rfsoc_fetch='full'")
    fs = _capture_fs(run, m)
    ph = np.exp(-2j * np.pi * f_bb * np.arange(nb) / fs).astype(np.complex64)
    sel = None
    if half_width_hz is not None:
        fr = np.fft.fftfreq(nb, 1 / fs)
        sel = np.flatnonzero(np.abs(fr - f_bb) <= float(half_width_hz))
        if not sel.size:
            raise ValueError("drive search band falls outside the captured span")
    out = []
    with np.load(p) as d:
        iq = d["iq"]
        n = (iq.shape[0] // nb) * nb
        step = max(nb, (1 << 22) // nb * nb)     # ~4 M samples per pass
        for i0 in range(0, n, step):
            i1 = min(i0 + step, n)
            z = np.empty(i1 - i0, dtype=np.complex64)
            z.real = iq[i0:i1, 0]
            z.imag = iq[i0:i1, 1]
            if sel is None:
                out.append(np.abs((z.reshape(-1, nb) * ph).mean(1)))
            else:
                P = np.abs(np.fft.fft(z.reshape(-1, nb), axis=1)[:, sel]) ** 2
                out.append(np.sqrt(P.sum(1)) / nb)
    if not out:
        raise ValueError("capture is shorter than one averaging block")
    return np.concatenate(out).astype(float)


def _schmitt(a, t_dn, t_up):
    """boolean "is on" with hysteresis: latch high at ``t_up``, low at
    ``t_dn``, hold the last decision in between (so envelope ripple around one
    threshold cannot chop a burst into fifty)."""
    hi, lo = a >= t_up, a <= t_dn
    idx = np.where(hi | lo, np.arange(a.size), -1)
    np.maximum.accumulate(idx, out=idx)          # most recent decisive sample
    return np.where(idx >= 0, hi[np.maximum(idx, 0)], False)


def _edge_time(a, k, lvl, step_s, rising, span=8):
    """time [s] of the ``a == lvl`` crossing near block ``k``.

    The Schmitt state flips at ``t_up``/``t_dn``, which is deliberately off the
    middle of the edge, so the state change alone is biased by however long the
    envelope takes to climb. Interpolating the real mid-level crossing between
    the two blocks that straddle it removes that bias and gets the edge to well
    under one block."""
    j0, j1 = max(0, k - span), min(a.size - 2, k + span)
    best = None
    for j in range(j0, j1 + 1):
        up = a[j] < lvl <= a[j + 1]
        if up if rising else (a[j] >= lvl > a[j + 1]):
            if best is None or abs(j - k) < abs(best - k):
                best = j
    if best is None:
        return (k + 1.0) * step_s               # no clean crossing: the flip
    frac = (lvl - a[best]) / (a[best + 1] - a[best])
    return (best + 0.5 + frac) * step_s         # +0.5: block centres


def drive_windows(run, m=None, f_drive_mhz=None, lo=None, sideband=-1,
                  phase="on", guard_us=0.0, time_unit="us", step_us=1.0,
                  thresh=0.5, hyst=0.15, min_us=None, merge_us=None,
                  tmax_us=None, search_mhz="auto", quiet=False,
                  return_envelope=False):
    """The drive spans MEASURED from one capture, not predicted from the config.

    :func:`windows_from_pulse` reads ``rfsoc_pulse_spec``, so it describes the
    one sequence the host programmed. When the DDR4 window outlives that
    sequence the board re-arms inside the record, reads the still-high signal
    as a fresh below->above crossing and fires the whole sequence again — RID
    11166 holds three sequences in a 15 ms window against a 4.5 ms program —
    and the predicted "off" gaps are then full of drive. Gating an OFF spectrum
    on them measures exactly what it was meant to exclude. This finds the
    bursts in the data instead, and is otherwise a drop-in::

        off = S.drive_windows(11166, 1, 355.0, phase="off", guard_us=20)
        S.analyze(11166, events=[1], tlim=off, time_unit="us", rbw_khz=10)

    The capture is mixed to the drive frequency and averaged in ``step_us``
    blocks, leaving the drive's envelope and little else; a Schmitt trigger
    ``thresh`` of the way from the off level to the on level (both robust
    percentiles, so any duty cycle from a few % to ~95 % works) cuts it into
    spans and each edge is interpolated between the straddling blocks.

    ``phase="off"`` returns the complement within the record. ``guard_us``
    trims both ends of every span, as in :func:`windows_from_pulse` — keep
    using it, the switching edges are broadband. ``min_us`` / ``merge_us``
    drop hair and heal one-block dropouts; ``return_envelope`` also hands back
    ``(t_us, amp, level)`` for when a run refuses to split cleanly.

    ``f_drive_mhz`` defaults to the run's ``pulse_freq``. It must be right to
    about ``1/(2*step_us)`` MHz or the box-car filters the drive away with
    everything else; if the two levels come back within 6 dB of each other this
    raises rather than return windows cut out of noise, and a flipped
    ``sideband`` is the usual reason. A drive that changes frequency (per-repeat
    ``pulse_repeat_freq_offsets_mhz`` or a chirp) is followed instead by the
    power within ``search_mhz`` of ``f_drive_mhz``: ``"auto"`` (default) takes
    the programmed offsets + 1 MHz when there are any and the single-frequency
    envelope otherwise, ``None`` forces the latter, a number sets the width."""
    run = _as_run(run)
    if not isinstance(m, dict):
        evs = _events(run, m)
        if not evs:
            raise ValueError(f"no capture {m!r} in this run")
        m = evs[0]
    cfg = (run["rfsoc"].get("rfsoc_status") or {}).get("config", {}) or {}
    if f_drive_mhz is None:
        f_drive_mhz = cfg.get("pulse_freq")
        if not f_drive_mhz:
            raise ValueError("no f_drive_mhz, and the run's config has no "
                             "pulse_freq to fall back on")
    fs = _capture_fs(run, m)
    f_bb = float(sideband) * (float(f_drive_mhz) * 1e6 - lo_hz(run, lo))
    nb = max(8, int(round(float(step_us) * 1e-6 * fs)))
    step_s, step_us = nb / fs, nb / fs * 1e6
    if isinstance(search_mhz, str):
        w = _drive_offset_span_mhz(cfg)
        search_mhz = w + 1.0 if w > 0 else None
    a = _drive_envelope(run, m, f_bb, nb,
                        None if search_mhz is None else float(search_mhz) * 1e6)

    if search_mhz is not None:
        # a hopping drive's level follows the DAC / line response over the
        # band (RID 11644: 9 dB weaker at 355-357 MHz), so a linear cut a
        # quarter of the way up from the off level misses the weak bursts;
        # the cut is made in dB instead, and the returned envelope is in dB
        a = 20 * np.log10(np.maximum(a, 1e-12))
    off_lvl, on_lvl = (float(np.percentile(a, 1.0)),
                       float(np.percentile(a, 99.0)))
    if search_mhz is not None:
        contrast = on_lvl - off_lvl
    else:
        contrast = 20 * np.log10(on_lvl / off_lvl) if off_lvl > 0 else np.inf
    if contrast < 6.0:
        raise ValueError(
            f"the {f_drive_mhz} MHz envelope only swings {contrast:.1f} dB "
            f"({off_lvl:.3g} -> {on_lvl:.3g} counts) — there is no on/off to "
            f"cut on. Check sideband= (the drive lands at +f_bb for +1, -f_bb "
            f"for -1), f_drive_mhz, and that this capture contains drive at all")
    swing = on_lvl - off_lvl
    mid = off_lvl + float(thresh) * swing
    on = _schmitt(a, mid - float(hyst) * swing, mid + float(hyst) * swing)

    T = a.size * step_s
    d = np.diff(on.astype(np.int8))
    ups = [_edge_time(a, k, mid, step_s, True) for k in np.flatnonzero(d == 1)]
    dns = [_edge_time(a, k, mid, step_s, False) for k in np.flatnonzero(d == -1)]
    if on[0]:
        ups.insert(0, 0.0)                      # burst already running at t=0
    if on[-1]:
        dns.append(T)                           # ... or still running at the end
    wins = [(u, v) for u, v in zip(ups, dns) if v > u]

    mn = (5 * step_us if min_us is None else float(min_us)) * 1e-6
    mg = (2 * step_us if merge_us is None else float(merge_us)) * 1e-6
    merged = []
    for w in wins:
        if merged and w[0] - merged[-1][1] < mg:
            merged[-1] = (merged[-1][0], w[1])
        else:
            merged.append(w)
    ons = [w for w in merged if w[1] - w[0] >= mn]
    if not ons:
        raise ValueError(f"every span found was shorter than min_us={mn*1e6:.1f}")

    tmax = T if tmax_us is None else float(tmax_us) * 1e-6
    offs, t = [], 0.0
    for u, v in ons:
        if u - t > mn:
            offs.append((t, u))
        t = v
    if tmax - t > mn:
        offs.append((t, tmax))

    if not quiet:
        dur = np.array([v - u for u, v in ons]) * 1e6
        per = np.diff([u for u, _ in ons]) * 1e6
        spec = run["rfsoc"].get("rfsoc_pulse_spec") or {}
        prog = int(spec.get("pulse_repeats", 0) or 0)
        print(f"[drive_windows] {m.get('npz', '?')}: {len(ons)} burst(s) at "
              f"{f_drive_mhz} MHz, {dur.mean():.1f} us long"
              + (f" (spread {np.ptp(dur):.1f})" if np.ptp(dur) > 2 * step_us else "")
              + (f", every {per.mean():.1f} us" if per.size else "")
              + f"; first at {ons[0][0]*1e6:.1f} us of {T*1e6:.0f} us, "
              f"on/off contrast {contrast:.0f} dB")
        if prog and len(ons) != prog:
            print(f"                the config programs {prog} — this record "
                  f"holds {len(ons) / prog:.3g}x that, so the board re-fired "
                  f"inside the window and windows_from_pulse() is wrong here")
        if ons[-1][1] >= T - step_s:
            print("                the last burst is still on when the record "
                  "ends, so its span is cut short by the capture, not by the drive")
        if np.ptp(dur) > 0.5 * dur.mean():
            print("                burst lengths vary by >50%, which a gated "
                  "drive should not: check sideband= (a mirrored image gates "
                  "too, just 20-30 dB down) and f_drive_mhz=, and raise step_us "
                  "if the envelope is noisy")

    wins = ons if str(phase).lower().startswith("on") else offs
    if not wins:
        raise ValueError(f"no {phase!r} spans in this capture")
    g, k = float(guard_us) * 1e-6, C._unit_scale("s", time_unit)
    out = [((u + g) * k, (v - g) * k) for u, v in wins if v - u > 2 * g]
    if not out:
        raise ValueError(f"guard_us={guard_us} is wider than every {phase} span")
    if len(out) < len(wins) and not quiet:
        print(f"[drive_windows] {len(wins) - len(out)} span(s) dropped: "
              f"narrower than 2*guard_us")
    if return_envelope:
        return out, (np.arange(a.size) + 0.5) * step_us, a, mid
    return out


def _drive_offset_span_mhz(cfg):
    """largest programmed drive offset (per-repeat or chirp), MHz"""
    offs = [0.0, cfg.get("pulse_chirp_start_offset_mhz") or 0.0,
            cfg.get("pulse_chirp_stop_offset_mhz") or 0.0,
            *(cfg.get("pulse_repeat_freq_offsets_mhz") or [])]
    return max(abs(float(o)) for o in offs)


def drive_frequency(run, m=None, f_drive_mhz=None, lo=None, sideband=-1,
                    frame_us=10.0, search_mhz=None, spans=None,
                    time_unit="us", min_db=10.0):
    """The drive frequency vs time, MEASURED from its crosstalk in the capture.

    Each ``frame_us`` frame (Hann window, 4x zero padding) is searched for its
    strongest line within ``search_mhz`` of ``f_drive_mhz`` (default the run's
    ``pulse_freq``, searched over the programmed chirp / per-repeat offsets
    plus 2 MHz, at least ±5 MHz), and the peak is placed between bins by a
    parabola in dB — to a few kHz on the ~50 dB crosstalk line. Frames outside
    the drive-ON ``spans`` (in ``time_unit``; default the measured ones,
    :func:`drive_windows`) or less than ``min_db`` above the median of the
    search band are NaN, so a plot breaks where the drive is off.

    Returns ``{"t", "f_mhz", "level_db", "on"}`` (t = frame centres in
    ``time_unit``, f in RF MHz)."""
    run = _as_run(run)
    if not isinstance(m, dict):
        evs = _events(run, m)
        if not evs:
            raise ValueError(f"no capture {m!r} in this run")
        m = evs[0]
    cfg = (run["rfsoc"].get("rfsoc_status") or {}).get("config", {}) or {}
    if f_drive_mhz is None:
        f_drive_mhz = cfg.get("pulse_freq")
        if not f_drive_mhz:
            raise ValueError("no f_drive_mhz, and the run's config has no "
                             "pulse_freq to fall back on")
    if search_mhz is None:
        search_mhz = max(5.0, _drive_offset_span_mhz(cfg) + 2.0)
    fs = _capture_fs(run, m)
    lo_f = lo_hz(run, lo)
    f_bb = float(sideband) * (float(f_drive_mhz) * 1e6 - lo_f)
    nb = max(16, int(round(float(frame_us) * 1e-6 * fs)))
    nfft = 4 * nb
    fr = np.fft.fftfreq(nfft, 1 / fs)
    sel = np.flatnonzero(np.abs(fr - f_bb) <= float(search_mhz) * 1e6)
    if not sel.size:
        raise ValueError("search band falls outside the captured span")
    sel = sel[np.argsort(fr[sel])]
    win = np.hanning(nb).astype(np.float32)
    path = os.path.join(run["rfsoc"]["fetch_dir"], m["npz"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} — rerun with rfsoc_fetch='full'")
    fb, lev, floor = [], [], []
    with np.load(path) as d:
        iq = d["iq"]
        n = (iq.shape[0] // nb) * nb
        step = max(nb, (1 << 22) // nb * nb)
        for i0 in range(0, n, step):
            i1 = min(i0 + step, n)
            z = np.empty(i1 - i0, dtype=np.complex64)
            z.real, z.imag = iq[i0:i1, 0], iq[i0:i1, 1]
            P = np.abs(np.fft.fft(z.reshape(-1, nb) * win, nfft, axis=1)
                       [:, sel]) ** 2
            L = 10 * np.log10(np.maximum(P, 1e-30))
            k = np.clip(np.argmax(L, 1), 1, len(sel) - 2)
            r = np.arange(len(k))
            y0, y1, y2 = L[r, k - 1], L[r, k], L[r, k + 1]
            den = y0 - 2 * y1 + y2
            dk = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1),
                          0.0)
            fb.append(fr[sel][k] + dk * (fs / nfft))
            lev.append(y1)
            floor.append(np.median(L, 1))
    fb, lev, floor = map(np.concatenate, (fb, lev, floor))
    t_s = (np.arange(fb.size) + 0.5) * nb / fs
    on = lev - floor >= float(min_db)
    k_u = C._unit_scale("s", time_unit)
    if spans is None:
        try:
            spans = drive_windows(run, m, f_drive_mhz=f_drive_mhz, lo=lo,
                                  sideband=sideband, thresh=0.25, quiet=True,
                                  time_unit=time_unit)
        except ValueError:
            spans = None
    if spans:
        half = 0.5 * nb / fs * k_u       # whole frame inside a span
        tu = t_s * k_u
        ins = np.zeros(tu.size, bool)
        for u, v in spans:
            ins |= (tu - half >= u) & (tu + half <= v)
        on &= ins
    f_rf = (lo_f + float(sideband) * fb) / 1e6
    return {"t": t_s * k_u, "f_mhz": np.where(on, f_rf, np.nan),
            "level_db": lev, "on": on}


def _drive_spans(run, m, mode, f_drive_mhz=None, lo=None, sideband=-1,
                 time_unit="us", kw=None):
    """drive-ON spans of one capture for an overlay, in ``time_unit``; ``None``
    (with a message) when they cannot be found, so the plot still draws."""
    try:
        if mode == "programmed":
            return windows_from_pulse(run, phase="on", time_unit=time_unit, m=m)
        # thresh 0.25, not drive_windows' 0.5: when the on-level steps down
        # inside a record (RID 11526 drops ~4 dB at 23 ms) the 0.5 cut sits
        # just under the lower level and chops those bursts apart
        kw = {"thresh": 0.25, "f_drive_mhz": f_drive_mhz, "lo": lo,
              "sideband": sideband, **(kw or {})}
        return drive_windows(run, m, phase="on", time_unit=time_unit, **kw)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"[band] RID {run.get('rid', '?')} {m.get('npz', '?')}: "
              f"no drive overlay — {e}")
        return None


def _events(run, events=None):
    return C._select_events(run, events)


def _resolve_events(specs, noise_events=None, what="spectrum"):
    """pick each spec's captures IN PLACE and drop the empty ones.

    A background run is NOT subject to the ``events`` filter meant for the
    signal runs — ``noise=11335`` with ``events=8`` must still give the whole
    background, not "RID 11335 has no capture 8" and a silently missing trace.
    ``noise_events`` restricts the background instead (default: all of it)."""
    keep = []
    for sp in specs:
        sp["ev"] = _events(sp["run"], noise_events if sp["noise"] else sp["events"])
        if sp["ev"]:
            keep.append(sp)
        else:
            which = ("background " if sp["noise"] else "")
            want = noise_events if sp["noise"] else sp["events"]
            avail = [C._event_number(m["npz"]) for m in _events(sp["run"])]
            print(f"[{what}] RID {sp['rid']}: no {which}DDR4 capture"
                  + ("" if want is None else f" matches events={want}")
                  + (f" — this run has {avail}" if avail else
                     " — this run has no fetched full capture (MR snapshots "
                     "only? rerun with rfsoc_fetch='full')"))
    specs[:] = keep
    return specs


def _envelope_fs(y, fs, t0, n_points=4000, step=None):
    """like :func:`sa_rfsoc_corr._envelope`, but the time axis is built from
    ``fs`` instead of being passed in — a full ``t`` array for a 55 M-sample
    record is 440 MB that is thrown away immediately after binning."""
    y = np.asarray(y)
    if step is None:
        step = 1 if len(y) <= 2 * n_points else int(np.ceil(len(y) / n_points))
    if step <= 1 or len(y) <= step:
        return t0 + np.arange(len(y)) / fs, y, y, y
    k = (len(y) // step) * step
    m = y[:k].reshape(-1, step)
    return (t0 + np.arange(m.shape[0]) * step / fs,
            m.min(1), m.max(1), m.mean(1))


# --------------------------------------------------------------------------- #
#  spectrum
# --------------------------------------------------------------------------- #
def spectrum(z, fs, lo=None, rbw_hz=1e4, window="hann", sideband=-1,
             average="mean", overlap=0.5, max_samples=None, quiet=False):
    """Welch spectrum of a complex baseband record, on an RF frequency axis.

    ``z`` is one complex array, or a LIST of them — several disjoint time
    windows of the same capture (see :func:`load_iq_windows`). Every window is
    transformed with the same ``nperseg``, so they share a frequency grid, and
    their segments are pooled into one average: the result is the spectrum of
    the selected time only, with no contribution from, and no discontinuity at,
    the gaps between windows.

    ``rbw_hz`` is the NOISE resolution bandwidth actually wanted: the segment
    length is ``nperseg = ENBW(window) * fs / rbw``, rounded up to an
    FFT-friendly length, so the returned ``rbw`` is the value achieved (printed
    in the plot title). It is the ONE knob — bin spacing is ``fs/nperseg``,
    finer than the RBW by the ENBW factor. Longer records simply give more
    segments to average: the noise floor gets smoother, the RBW does not change.
    The RBW a gated spectrum can reach is capped by the SHORTEST window:
    ``rbw >= ENBW(window) / T_window``, so 0.5 ms gaps cannot resolve better
    than ~3 kHz no matter what you ask for. The request is coarsened (with a
    message) rather than windows being dropped, so every window you asked for
    is actually used; ``nwin`` reports how many were.

    Returns ``{"f": RF frequencies [Hz], "p": power per RBW bin [counts²],
    "rbw": achieved RBW [Hz], "nperseg", "nseg", "nwin", "fs", "lo"}``."""
    from scipy import signal as ss
    from scipy.fft import next_fast_len
    enbw = _ENBW.get(str(window).lower(), 1.5)
    pieces = ([np.asarray(z)] if isinstance(z, np.ndarray)
              else [np.asarray(x) for x in z])
    if max_samples:                        # BEFORE nperseg is chosen, so the
        pieces = [x[:int(max_samples)]     # reported rbw/nperseg stay truthful
                  for x in pieces]
    # clamp by the SHORTEST window, not the longest: a window one sample short
    # of the clamp would otherwise be dropped, so asking for a finer RBW than
    # the windows can support would silently discard all but the longest of
    # them. Coarsening everything is the predictable failure, and it says so.
    shortest = min(len(x) for x in pieces)
    # an FFT-friendly length just long enough to reach the RBW asked for, so
    # the achieved RBW lands on (or a hair below) the request instead of on the
    # next 5-smooth length up
    n = min(int(next_fast_len(int(np.ceil(max(8.0, enbw * fs / float(rbw_hz)))))),
            shortest, 1 << 23)
    nov = int(n * overlap)
    if n < enbw * fs / float(rbw_hz) - 1 and not quiet:
        lim = ("the 2**23-sample cap" if n >= shortest > (1 << 23) or n == (1 << 23)
               else f"the shortest window ({shortest} samples, "
                    f"{shortest / fs * 1e3:.3f} ms)")
        print(f"[spectrum] RBW coarsened to {enbw * fs / n / 1e3:.3f} kHz "
              f"(asked {rbw_hz / 1e3:.3f} kHz): reaching it needs nperseg="
              f"{int(np.ceil(enbw * fs / float(rbw_hz)))} samples, limited by "
              f"{lim}. A gated spectrum cannot resolve finer than "
              f"~ENBW/T_window.")
    keep = [x for x in pieces if len(x) >= n]
    if not keep:
        raise ValueError(f"every window is shorter than nperseg={n} "
                         f"({n / fs * 1e3:.4f} ms) — raise rbw_khz or widen them")
    if len(keep) < len(pieces) and not quiet:
        print(f"[spectrum] {len(pieces) - len(keep)} of {len(pieces)} windows "
              f"are shorter than nperseg={n} ({n / fs * 1e3:.4f} ms) and were "
              f"dropped — raise rbw_khz to keep them")
    # one Welch per window, then pool. Weighting each window's result by ITS
    # OWN segment count is what makes the mean identical to running Welch over
    # the concatenation, without a long window quietly counting the same as a
    # short one
    acc, wts, f = [], [], None
    for x in keep:
        f, pw = ss.welch(x, fs=fs, window=window, nperseg=n, noverlap=nov,
                         detrend=False, return_onesided=False,
                         scaling="spectrum", average=average)
        acc.append(pw)
        wts.append(max(1, (len(x) - nov) // (n - nov)))
    P, wts = np.asarray(acc, float), np.asarray(wts, float)
    if str(average).startswith("med") and len(P) > 1:
        # NOTE: this is the median ACROSS windows of each window's own
        # (already median-averaged) spectrum, not the median over the pooled
        # segments — close, but not the same estimator. average="mean" is exact.
        p = np.median(P, 0)
    else:
        p = (P * wts[:, None]).sum(0) / wts.sum()
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    lo = float(lo if lo is not None else 0.0)
    if sideband < 0:                       # conjugate DDC: RF = LO - f_bb
        f, p = -f[::-1], p[::-1]
    return {"f": lo + f, "p": np.asarray(p, float), "rbw": enbw * fs / n,
            "nperseg": n, "nseg": int(wts.sum()), "nwin": len(keep),
            "fs": fs, "lo": lo}


# --------------------------------------------------------------------------- #
#  spectrogram: the same spectrum, but resolved in time instead of averaged
# --------------------------------------------------------------------------- #
def _capture_fs(run, m):
    """the capture's sample rate [Hz], read WITHOUT materialising ``iq``."""
    p = os.path.join(run["rfsoc"]["fetch_dir"], m["npz"] if isinstance(m, dict) else m)
    with np.load(p) as d:
        return (float(d["fs_msps"]) * 1e6 if "fs_msps" in d.files
                else C.F_OUT_MHZ * 1e6)


def _capture_nsamples(run, m, fs):
    """length of a capture in samples, from the manifest / status rather than
    from the array itself — reading ``iq.shape`` would load all 55 M samples."""
    if isinstance(m, dict) and m.get("n_samples"):
        return int(m["n_samples"])
    st = run["rfsoc"].get("rfsoc_status") or {}
    if st.get("t_capture_s"):
        return int(float(st["t_capture_s"]) * fs)
    p = os.path.join(run["rfsoc"]["fetch_dir"],
                     m["npz"] if isinstance(m, dict) else m)
    with np.load(p) as d:
        return int(d["iq"].shape[0])


def _load_iq_frames(run, m, starts, nsamp):
    """``nsamp``-long complex64 frames starting at the sample indices
    ``starts``, from one open of the .npz.

    :func:`load_iq_windows` takes times and rounds each end independently, so
    two frames can come back one sample different in length — and a differing
    length makes :func:`spectrum` choose a different ``nperseg``, which would
    put the frames of one spectrogram on different frequency grids. Indexing in
    samples keeps every frame exactly the same size, so the grid is shared and
    the result is a rectangular array."""
    p = os.path.join(run["rfsoc"]["fetch_dir"],
                     m["npz"] if isinstance(m, dict) else m)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} — rerun with rfsoc_fetch='full'")
    d = np.load(p)
    iq = d["iq"]
    out = []
    for i0 in starts:
        i0 = int(i0)
        if i0 + nsamp > iq.shape[0]:
            break
        z = np.empty(nsamp, dtype=np.complex64)
        z.real = iq[i0:i0 + nsamp, 0]
        z.imag = iq[i0:i0 + nsamp, 1]
        out.append(z)
    return out


def _warn_frame_aliasing(run, dt_s, span_s, navg):
    """note when the frames are too long to resolve the run's pulse train.

    Each frame is a box-car average over its whole length, so ``nframes`` is a
    sampling rate and the pulse train is the signal being sampled. Once a frame
    spans a sizeable part of a pulse period, every frame contains nearly the
    same amount of drive and the gating flattens out; at an EXACT multiple of
    the period it disappears completely and the drive reads as a steady line
    that was never steady. It is the wagon-wheel effect, and it is silent —
    the plot looks clean and is wrong — so it is worth saying out loud."""
    spec = (run["rfsoc"] or {}).get("rfsoc_pulse_spec")
    if not isinstance(spec, dict):
        return
    on = float(spec.get("pulse_on_us", spec.get("pulse_length_us", 0.0)) or 0.0)
    off = float(spec.get("pulse_off_us", 0.0) or 0.0)
    if on <= 0 or off <= 0:
        return
    short_us, per_us, dt_us = min(on, off), on + off, dt_s * 1e6
    if dt_us <= short_us / 3:              # >=3 frames across the shortest
        return                             # phase: the train is resolved
    want = int(np.ceil(span_s / (short_us / 4 * 1e-6)))
    ratio = dt_us / per_us
    head = (f"[spectrogram] frames are {dt_us:.0f} us long against a "
            f"{per_us:.0f} us pulse period ({on:.0f} on / {off:.0f} off)")
    if dt_us < short_us:                   # resolved, but only just
        print(f"{head}: the {short_us:.0f} us phase spans only "
              f"{short_us / dt_us:.1f} frames, so its edges will be soft. "
              f"nframes>={want} puts 4 frames across it.")
        return
    flat = abs(ratio - round(ratio)) < 0.06 and ratio >= 0.94
    print(f"{head} — a frame is longer than the {short_us:.0f} us phase, so the "
          f"gating is ALIASED"
          + (f" and, at {ratio:.2f} of a period, flattened away entirely: a "
             f"pulsed drive will read as a steady line" if flat else "")
          + f". Use nframes>={want}."
          + (f" (navg={navg} also narrows each frame to its first segments, "
             f"which strobes the train harder — navg=0 averages the whole "
             f"frame.)" if navg else ""))


def spectrogram(run, m, lo=None, rbw_hz=5e4, nframes=200, navg=0,
                window="hann", sideband=-1, average="mean", overlap=0.5,
                tlim=None, time_unit="us"):
    """Spectrum of one capture as a function of time: a ``(nt, nf)`` array.

    :func:`spectrum` pools every segment of the record into ONE average, which
    is what you want for a noise floor and exactly wrong for a level that
    moves — a drive that gates on and off, or a spur that changes state partway
    through, averages into a single number that describes neither phase. This
    slices the capture into ``nframes`` consecutive frames and transforms each
    one on its own, so the time axis survives.

    ``nframes`` is a SAMPLING RATE, not just a cosmetic setting: each frame is
    a box-car average over its own length, so a frame comparable to a pulse
    period contains nearly the same amount of drive as its neighbours and the
    gating flattens out — at an exact multiple of the period it vanishes and a
    pulsed drive reads as a steady line. Keep frames under about a quarter of
    the shortest on/off phase; the function says so when they are not.

    The two resolutions trade off against each other through the record: the
    frame length is ``span / nframes`` and the segment length is
    ``ENBW(window) * fs / rbw_hz``, so asking for many frames AND a fine RBW
    eventually leaves under one segment per frame and :func:`spectrum`
    coarsens the RBW (it says so). ``nframes=200`` over a 100 ms capture gives
    0.5 ms frames, which resolve a 1 ms / 0.5 ms pulse train.

    ``navg`` caps how much of each frame is actually transformed: ``0`` (the
    default) uses all of it, and a small number — ``navg=4`` averages four
    Welch segments and reads only the samples those need — turns a 55 M-sample
    capture into a few hundred MB less work for the same picture. The samples
    come from the START of each frame, so with a frame straddling a pulse edge
    a capped ``navg`` sees only the earlier phase.

    ``tlim=(t0, t1)`` restricts the whole thing to part of the capture (one
    window only — the frames must be consecutive for the time axis to mean
    anything). Everything else is :func:`spectrum`'s.

    Returns ``{"t": frame-centre times [s into the capture], "f": RF
    frequencies [Hz], "P": power per RBW bin [counts²], shape (len(t), len(f)),
    "rbw", "nperseg", "nseg", "dt", "fs", "lo"}``."""
    from scipy.fft import next_fast_len
    run = _as_run(run)
    fs = _capture_fs(run, m)
    ntot = _capture_nsamples(run, m, fs)
    wins = _norm_windows(tlim)
    if wins is not None and len(wins) > 1:
        raise ValueError("spectrogram takes a single (t0, t1) — its frames have "
                         "to be consecutive for the time axis to mean anything")
    to_s = C._unit_scale(time_unit, "us") * 1e-6
    i0, i1 = 0, ntot
    if wins:
        if wins[0][0] is not None:
            i0 = max(0, int(float(wins[0][0]) * to_s * fs))
        if wins[0][1] is not None:
            i1 = min(i1, int(np.ceil(float(wins[0][1]) * to_s * fs)))
    if i1 - i0 < 16:
        raise ValueError(f"tlim {tlim} selects {i1 - i0} samples")

    nframes = max(1, int(nframes))
    step = (i1 - i0) / nframes                     # frame pitch, in samples
    nsamp = int(step)                              # frame length, in samples
    enbw = _ENBW.get(str(window).lower(), 1.5)
    if navg:                                       # only load what navg needs
        n = min(int(next_fast_len(int(np.ceil(max(8.0, enbw * fs / float(rbw_hz)))))),
                nsamp, 1 << 23)
        nov = int(n * overlap)
        nsamp = min(nsamp, n + max(0, int(navg) - 1) * max(1, n - nov))
    if nsamp < 16:
        raise ValueError(f"nframes={nframes} leaves {nsamp} samples per frame — "
                         f"lower it or widen tlim")

    starts = [int(i0 + k * step) for k in range(nframes)]
    zs = _load_iq_frames(run, m, starts, nsamp)
    if not zs:
        raise ValueError("no frame fits in the capture")
    lo = lo_hz(run, None) if lo is None else float(lo)
    rows, f, sx = [], None, None
    for k, z in enumerate(zs):
        # every frame is the same length, so the RBW note would be identical
        # for all of them — let the first frame speak and silence the rest
        sx = spectrum(z, fs, lo=lo, rbw_hz=rbw_hz, window=window,
                      sideband=sideband, average=average, overlap=overlap,
                      quiet=bool(k))
        f = sx["f"]
        rows.append(sx["p"])
    t = np.array([(s + nsamp / 2) / fs for s in starts[:len(rows)]])
    _warn_frame_aliasing(run, step / fs, (i1 - i0) / fs, navg)
    return {"t": t, "f": f, "P": np.vstack(rows), "rbw": sx["rbw"],
            "nperseg": sx["nperseg"], "nseg": sx["nseg"], "dt": step / fs,
            "fs": fs, "lo": lo}


def set_dbm_calibration(peak_dbm, peak_db_counts):
    """Pin the dBm scale from ONE measurement: the level a tone reads on the
    spectrum analyser (``peak_dbm``) and what the same tone reads here
    (``peak_db_counts``, the "peak … dB" the summary prints with the
    calibration still at 0). Sets and returns :data:`DBM_CAL_DB`."""
    global DBM_CAL_DB
    DBM_CAL_DB = float(peak_dbm) - float(peak_db_counts)
    print(f"[dBm] DBM_CAL_DB = {DBM_CAL_DB:+.2f} dB "
          f"({peak_db_counts:+.1f} dB re 1 count  ==  {peak_dbm:+.1f} dBm)")
    return DBM_CAL_DB


def _offset(dbm_offset):
    """the dB offset actually applied: an explicit ``dbm_offset`` wins, else the
    module-wide :data:`DBM_CAL_DB`."""
    return float(DBM_CAL_DB if dbm_offset is None else dbm_offset)


def _db(p, db_ref=1.0, dbm_offset=0.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (10 * np.log10(np.where(p > 0, p, np.nan) / db_ref ** 2)
                + _offset(dbm_offset))


def _legend_below(ax, h, l, fontsize, grow=True):
    """legend centred under ``ax`` that does not eat into the plot.

    Under constrained layout a legend outside the axes is paid for by the
    axes: every extra row, or a row wider than the figure, shrinks the plot.
    Here the columns are cut until the legend fits the figure width, and —
    when ``grow`` (the figure is ours to resize) — the figure is made taller
    by exactly the height the axes lost, so the plot keeps its size."""
    fig = ax.figure
    eng = fig.get_layout_engine()
    W, H = fig.get_size_inches()
    if eng is not None:
        eng.execute(fig)
    h0 = ax.get_position().height * H
    r = fig.canvas.get_renderer()
    for ncol in range(min(3, len(h)), 0, -1):
        leg = ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                        ncol=ncol, frameon=False, fontsize=fontsize)
        if ncol == 1 or leg.get_window_extent(r).width <= 0.98 * W * fig.dpi:
            break
    if grow and eng is not None:
        # the legend's offset is in axes fractions, so growing the axes moves
        # it too — a few passes settle it
        for _ in range(4):
            eng.execute(fig)
            H = fig.get_size_inches()[1]
            lost = h0 - ax.get_position().height * H
            if lost <= 0.01:
                break
            fig.set_size_inches(W, H + lost)
    return leg


def _crop(f, p, center, span):
    if span is None:
        return f, p
    c = float(center if center is not None else np.mean(f))
    w = (f >= c - span / 2) & (f <= c + span / 2)
    return (f[w], p[w]) if w.any() else (f, p)


# --------------------------------------------------------------------------- #
#  colours: the background is grey, every signal curve gets its own colour
# --------------------------------------------------------------------------- #
def _noise_alpha(noise_alpha, noise_on_top):
    """how opaque the background curve should be.

    ``None`` means "pick for me": a curve drawn BEHIND the signal may as well
    be opaque, but one drawn in FRONT has to be see-through or it hides the
    very traces it is there to be compared against."""
    if noise_alpha is not None:
        return float(noise_alpha)
    return 0.70 if noise_on_top else 0.95


NOISE_COLOR = "k"          # the background (noise) curve: black, in the back
NOISE_BAND_COLOR = "0.45"  # grey spread band around an averaged background
DRIVE_COLOR = "tab:green"  # drive-ON spans shaded behind the in-band trace
DRIVE_F_COLOR = "darkgreen"  # measured drive frequency, right axis
MAX_TRACE_POINTS = 1_000_000  # cap on a band-filtered trace (plot_band_filtered)


def _is_grey(c):
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(c)
    return max(r, g, b) - min(r, g, b) < 0.10


def _sig_colors(n, cmap=None):
    """``n`` distinct colours for the SIGNAL curves, with the greys removed.

    tab10/tab20 both contain a grey of their own (``tab:gray``), and the
    background is drawn achromatic (black line, grey spread band) — a signal
    curve in that grey would read as a background one. Ask the palette for a
    few extra colours instead and drop the achromatic ones."""
    if n <= 0:
        return []
    for k in range(n, n + 13):
        keep = [c for c in C._event_colors(k, cmap) if not _is_grey(c)]
        if len(keep) >= n:
            return keep[:n]
    return C._event_colors(n, cmap)


def _bg_colors(base, k):
    """``k`` shades of the background colour — grey shades for a grey base.

    ``C._shades`` rebuilds its tints in HLS at a fixed hue, which for an
    achromatic base (``"k"``, ``"0.45"``, …) is hue 0: the family it returns
    drifts towards pink. Ramp the lightness instead and keep r = g = b."""
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(base)
    if not _is_grey(base):
        return C._shades(base, k)
    if k <= 1:
        return [(r, g, b)]
    l0 = (r + g + b) / 3
    return [(x, x, x) for x in np.linspace(max(0.12, l0 - 0.22),
                                           min(0.78, l0 + 0.22), k)]


def plot_rf_spectrum(runs, noise=None, events=None, lo_mhz=None, rbw_khz=10.0,
                     span_mhz=None, center_mhz=None, window="hann", sideband=-1,
                     average="mean", tlim=None, time_unit="us", db_ref=1.0,
                     dbm_offset=None, dbm=True, band_mhz=None, figsize=None,
                     ylim=None, lw=1.2, big_font=True, cmap=None,
                     color_by="auto", noise_color=NOISE_COLOR, noise_lw=None,
                     noise_alpha=None, noise_on_top=False, noise_average=True,
                     noise_stat="mean", noise_events=None, zoom_mhz=None,
                     zoom_khz=None, zoom_mode="panel", ax=None,
                     legend_loc="best", title=None, label_scan=False,
                     return_data=False):
    """RF spectrum of the DDR4 captures — every event overlaid on one axes.

    ``runs``/``noise``/``events`` work exactly as in
    :func:`sa_rfsoc_corr.plot_ddr4_events_multi`: RIDs, ``.h5`` paths, loaded
    runs, ``(rid, events)`` tuples or spec dicts, and a run named in ``noise``
    is drawn in grey as the background spectrum (it does not have to be listed
    in ``runs``).

    ``rbw_khz`` sets the resolution bandwidth and ``span_mhz``/``center_mhz``
    the plotted window (the span defaults to everything the sample rate
    covers, ``fs`` = 552.96 MHz wide, and the centre to the LO).
    ``lo_mhz`` overrides the LO taken from the run metadata, and
    ``sideband=-1`` (default) is the conjugated DDC the readout uses;
    ``+1`` mirrors the spectrum about the LO.
    ``band_mhz=(f1, f2)`` shades a band of interest — the same band you would
    then pass to :func:`plot_band_filtered`.

    ``tlim=(t0, t1)`` (in ``time_unit``) restricts the analysis to part of the
    capture, e.g. the few hundred µs around an event. Several disjoint windows
    ``tlim=[(a0, a1), (b0, b1), ...]`` are pooled into ONE spectrum, which is
    how you analyse only the drive-off gaps, or only the pulses, without the
    other phase contributing to the average.

    y is ``10·log10`` of the power in each RBW bin, labelled **dBm** via
    :data:`DBM_CAL_DB` (or an explicit ``dbm_offset``). With the calibration
    still at its 0 dB default the scale is relative — 0 dBm ≡ 0 dB re 1 count —
    and the plot says so in a corner note; :func:`set_dbm_calibration` pins it
    to a spectrum-analyser reading. ``dbm=False`` labels the axis
    "dB re 1 count" instead.

    ``noise=<rid>`` adds the background spectrum of that run: by default every
    capture in it is averaged into ONE black dashed trace
    (``RID 11338 · mean of 11 captures [bg]``), drawn BEHIND the signal traces
    so that it reads as the floor the coloured curves stand on rather than as
    one more curve (``noise_on_top=True`` puts it in front). The average
    is taken in POWER (linear), not in dB, which is the meaningful average for
    a noise floor; ``noise_stat="median"`` is the robust alternative when one
    capture of the noise run caught a real event.

    ``noise_events`` selects which of the noise run's captures go into that
    average (default: all of them, independent of the ``events`` filter used
    for the signal runs). ``noise_average=False`` goes back to one trace per
    background capture. ``noise_color`` (default black, :data:`NOISE_COLOR`),
    ``noise_lw``, ``noise_alpha`` and ``noise_on_top`` control how loud it is
    and whether it sits behind or in front of the signal.

    ``zoom_mhz`` adds a close-up of the spectrum around one RF frequency (or a
    list of them), ``zoom_khz`` wide (one width for all, or one per zoom;
    default 40 × the RBW). The full spectrum stays as it is, the zoomed
    window is shaded and numbered on it (Z1, Z2, …), and each close-up is
    drawn with x as the offset from its centre in kHz, y autoscaled to what
    it shows. The close-ups use the uncropped spectrum, so they may lie
    outside ``span_mhz``. ``zoom_mode="panel"`` (default) puts them in a
    column right of the spectrum; ``"inset"`` draws them inside the spectrum
    axes (also what happens when you pass your own ``ax``)."""
    import matplotlib.pyplot as plt
    specs = C._norm_run_specs(runs, noise=noise, events=events)
    _resolve_events(specs, noise_events)
    scan_line = _label_scans(specs, label_scan)
    if not specs:
        print("no DDR4 capture matches")
        return
    sig = [sp for sp in specs if not sp["noise"]]
    per_event = (color_by == "event" or (color_by == "auto" and len(sig) <= 1))
    if per_event:
        pal = _sig_colors(sum(len(sp["ev"]) for sp in sig), cmap)
        i = 0
        for sp in sig:
            sp["colors"] = pal[i:i + len(sp["ev"])]
            i += len(sp["ev"])
    else:
        for sp, col in zip(sig, _sig_colors(len(sig), cmap)):
            sp["colors"] = C._shades(sp["color"] or col, len(sp["ev"]))
    for sp in specs:
        if sp["noise"]:
            sp["colors"] = _bg_colors(noise_color, max(1, len(sp["ev"])))

    zooms = _zoom_windows(zoom_mhz, zoom_khz, rbw_khz)
    out, rbw_got, nseg = [], None, None
    with C._rc(big_font=big_font):
        zaxes = []
        own_fig = ax is None
        if ax is None and zooms and zoom_mode == "panel":
            fig = plt.figure(constrained_layout=True,
                             figsize=figsize or (15.0, max(5.8, 3.2 * len(zooms))))
            gs = fig.add_gridspec(len(zooms), 2, width_ratios=(2.3, 1))
            ax = fig.add_subplot(gs[:, 0])
            zaxes = [fig.add_subplot(gs[i, 1]) for i in range(len(zooms))]
        elif ax is None:
            fig, ax = plt.subplots(constrained_layout=True,
                                   figsize=figsize or (10.5, 5.8))
        inset = bool(zooms) and not zaxes
        if inset:                              # side by side, top right
            w, gap = min(0.36, 0.9 / len(zooms) - 0.02), 0.02
            zaxes = [ax.inset_axes([0.99 - (len(zooms) - i) * (w + gap) + gap,
                                    0.56, w, 0.40])
                     for i in range(len(zooms))]
        crop = (None if center_mhz is None else center_mhz * 1e6,
                None if span_mhz is None else span_mhz * 1e6)

        def _draw(f, p, lab, col, bg, f0, ev=None, rid=None):
            sty = dict(color=col, lw=(noise_lw or lw * 1.35) if bg else lw,
                       ls=(0, (5, 2.5)) if bg else "-",
                       alpha=_noise_alpha(noise_alpha, noise_on_top) if bg else 1.0,
                       zorder=(3.4 if noise_on_top else 1.8) if bg else 2.5)
            for za, (zc, zw) in zip(zaxes, zooms):
                # one RBW bin of margin so the trace reaches the panel edges
                k = np.abs(f - zc) <= zw / 2 + (rbw_got or 0)
                if k.any():
                    za.plot((f[k] - zc) / 1e3, _db(p[k], db_ref, dbm_offset),
                            **sty)
            f, p = _crop(f, p, f0 if crop[0] is None else crop[0], crop[1])
            ax.plot(f / 1e6, _db(p, db_ref, dbm_offset), label=lab, **sty)
            out.append({"rid": rid, "event": ev, "label": lab, "color": col,
                        "noise": bg, "f": f, "p": p, "rbw": rbw_got, "lo": f0})

        for sp in specs:
            f0 = lo_hz(sp["run"], lo_mhz)
            bg = sp["noise"]
            # a background run is averaged over ALL its captures (unless
            # noise_events restricts it) into one trace; signal runs keep one
            # trace per capture
            ev_list = sp["ev"]
            stack, fref = [], None
            for m, col in zip(ev_list, list(sp["colors"]) + [noise_color] * len(ev_list)):
                try:
                    zs, fs, _ = load_iq_windows(sp["run"], m, tlim=tlim,
                                                time_unit=time_unit)
                except (FileNotFoundError, ValueError) as e:
                    print(f"[spectrum] RID {sp['rid']} {m['npz']}: {e}")
                    continue
                sx = spectrum(zs, fs, lo=f0, rbw_hz=rbw_khz * 1e3, window=window,
                              sideband=sideband, average=average)
                del zs
                rbw_got, nseg = sx["rbw"], sx["nseg"]
                if bg and noise_average:
                    if fref is None:
                        fref = sx["f"]
                    stack.append(sx["p"] if len(sx["f"]) == len(fref)
                                 else np.interp(fref, sx["f"], sx["p"]))
                    continue
                _draw(sx["f"], sx["p"],
                      f"{sp['label']} · {C._event_label(m['npz'])}"
                      + (" [bg]" if bg else ""), col, bg, f0,
                      C._event_number(m["npz"]), sp["rid"])
            if stack:
                # average the POWER, not the dB — the mean of a noise floor
                rows = np.vstack(stack)
                pm = (np.nanmedian(rows, 0) if str(noise_stat).startswith("med")
                      else np.nanmean(rows, 0))
                _draw(fref, pm,
                      f"{sp['label']} · {noise_stat} of {len(stack)} capture(s) [bg]",
                      noise_color, True, f0, None, sp["rid"])
        if not out:
            print("[spectrum] nothing to plot")
            return
        if band_mhz is not None:
            ax.axvspan(band_mhz[0], band_mhz[1], color="0.45", alpha=.12, lw=0,
                       zorder=0.5, label=f"band {band_mhz[0]:g}–{band_mhz[1]:g} MHz")
            for fx in band_mhz:
                ax.axvline(fx, color="0.35", lw=1.0, ls=(0, (4, 3)), alpha=.75,
                           zorder=0.6)
        for i, (za, (zc, zw)) in enumerate(zip(zaxes, zooms), 1):
            ax.axvspan((zc - zw / 2) / 1e6, (zc + zw / 2) / 1e6, color="C1",
                       alpha=.18, lw=0, zorder=0.4)
            ax.axvline(zc / 1e6, color="C1", lw=.8, alpha=.6, zorder=0.4)
            ax.annotate(f"Z{i}", (zc / 1e6, 1), xycoords=("data", "axes fraction"),
                        xytext=(0, -3), textcoords="offset points",
                        ha="center", va="top", fontsize=10, color="C1",
                        annotation_clip=True)
            if band_mhz is not None:           # the band, as seen in the zoom
                za.axvspan((band_mhz[0] * 1e6 - zc) / 1e3,
                           (band_mhz[1] * 1e6 - zc) / 1e3, color="0.45",
                           alpha=.12, lw=0, zorder=0.5)
            za.set_xlim(-zw / 2e3, zw / 2e3)
            za.grid(alpha=.3)
            # the inset sits on top of the traces: keep its text small
            fz = 9 if inset else None
            if fz:
                za.tick_params(labelsize=8)
            za.set_title(f"Z{i}: {zc/1e6:.4f} MHz", fontsize=fz)
            za.set_xlabel(f"f − {zc/1e6:.4f} MHz [kHz]", fontsize=fz)
            if not inset:
                za.set_ylabel("dBm" if dbm else "dB", fontsize=fz)
            else:
                za.set_facecolor("white")
                za.set_zorder(5)
        h, l = ax.get_legend_handles_labels()
        fs_leg = max(9, plt.rcParams["legend.fontsize"] - 1)
        if legend_loc == "best":
            _legend_below(ax, h, l, fs_leg, grow=own_fig)
        else:
            ax.legend(h, l, loc=legend_loc, fontsize=fs_leg, framealpha=.9)
        lo_show = out[0]["lo"] / 1e6
        if title is None:
            title = (f"RF spectrum — LO {lo_show:g} MHz, RBW "
                     f"{rbw_got/1e3:.2f} kHz, {nseg} avg"
                     + (f", span {span_mhz:g} MHz" if span_mhz else "")
                     + _tlim_label(tlim, time_unit))
        import textwrap
        ax.set_title(_with_scan(textwrap.fill(title, 78), scan_line))
        ax.set_xlabel("RF frequency [MHz]")
        ax.set_ylabel("Normalized Power Spectrum (dBm)" if dbm else
                      "power in RBW [dB re 1 count]")
        if span_mhz is None:                  # no span asked for -> show it all
            ax.set_xlim(min(t["f"][0] for t in out) / 1e6,
                        max(t["f"][-1] for t in out) / 1e6)
        # if dbm and not _offset(dbm_offset):
        #     # a corner note would land on the traces — put it under the axes,
        #     # left of the legend
        #     ax.figure.text(0.005, 0.004,
        #                    "dBm uncalibrated: 0 dBm ≡ 0 dB re 1 count — set "
        #                    "S.DBM_CAL_DB / S.set_dbm_calibration(sa_dbm, here_db)",
        #                    fontsize=8.5, color="0.45", va="bottom", ha="left")
        if ylim is not None:
            ax.set_ylim(*ylim)
    return (ax, {"spectra": out, "rbw": rbw_got, "nseg": nseg,
                 "zoom_axes": zaxes}) if return_data else ax


def _zoom_windows(zoom_mhz, zoom_khz, rbw_khz):
    """``[(centre_hz, width_hz), ...]`` for :func:`plot_rf_spectrum`'s
    ``zoom_mhz``/``zoom_khz``; the width defaults to 40 RBW bins."""
    if zoom_mhz is None:
        return []
    cs = list(np.atleast_1d(np.asarray(zoom_mhz, float)))
    ws = list(np.atleast_1d(np.asarray(40 * rbw_khz if zoom_khz is None
                                       else zoom_khz, float)))
    if len(ws) == 1:
        ws = ws * len(cs)
    if len(ws) != len(cs):
        raise ValueError(f"zoom_khz: {len(ws)} widths for {len(cs)} zoom centres")
    return [(c * 1e6, w * 1e3) for c, w in zip(cs, ws)]


def _reduce_f(f, P, nf_max, how="max"):
    """block-reduce the frequency axis for display.

    A full-span spectrogram is ``nframes x nperseg`` cells — 200 x 16632 here —
    which pcolormesh will draw one quad at a time and no screen can resolve.
    Reducing in blocks keeps it responsive; ``"max"`` is the spectrum-analyser's
    peak detect and is what keeps a narrow spur visible, where ``"mean"``
    dilutes it into the floor but reports honest levels."""
    nf = len(f)
    if nf_max is None or nf <= int(nf_max):
        return f, P, 1
    k = int(np.ceil(nf / float(nf_max)))
    m = (nf // k) * k
    fb = f[:m].reshape(-1, k).mean(1)
    Pb = P[:, :m].reshape(P.shape[0], -1, k)
    return fb, (Pb.max(2) if how == "max" else Pb.mean(2)), k


def plot_spectrogram(runs, events=None, noise=None, lo_mhz=None, rbw_khz=50.0,
                     nframes=200, navg=0, span_mhz=None, center_mhz=None,
                     band_mhz=None, window="hann", sideband=-1, average="mean",
                     tlim=None, time_unit="ms", relative="none", db_ref=1.0,
                     dbm_offset=None, dbm=True, cmap=None, vmin=None, vmax=None,
                     clip=(1.0, 99.9), nf_max=None, nf_reduce="max",
                     xlim=None, ylim=None, clim_zoom=False,
                     pulse=False, figsize=None, big_font=True, sharec=True,
                     title=None, label_scan=False, ax=None, return_data=False):
    """Spectrum vs time as a heatmap — one panel per capture.

    x is time in the capture, y is RF frequency and the colour is the power in
    each RBW bin. Where :func:`plot_rf_spectrum` averages the whole record into
    one curve, this keeps the time axis, so anything that MOVES — the drive
    gating on and off, a spur that changes state partway through the capture,
    a level that drifts over the 100 ms — shows up as structure instead of
    being averaged away.

    ``runs``/``events``/``noise`` are :func:`plot_rf_spectrum`'s, and every
    selected capture gets its own panel on a shared time, frequency and colour
    axis, so panels are directly comparable event to event. ``nframes`` sets
    the time resolution and ``rbw_khz`` the frequency resolution; they trade
    off through the record length (see :func:`spectrogram`). ``navg`` caps the
    samples read per frame — worth setting to 4–8 on a full 100 ms capture.

    ``relative`` picks what the colour means, and with it the colour map:

    * ``"none"`` — absolute level, on a sequential map (dark = quiet).
    * ``"median"`` / ``"mean"`` — dB relative to that panel's own time-median
      (or mean) spectrum, on a diverging map centred at 0 dB. **This is the
      view for a trend**: every static spur and the whole shape of the
      passband subtract away, and only what actually changed during the
      capture is left, red above / blue below its own average.
    * ``"first"`` — dB relative to the first frame, for a level that drifts
      monotonically rather than switching.

    ``span_mhz``/``center_mhz`` crop the frequency axis (do use them — the full
    553 MHz span is mostly empty), ``band_mhz=(f1, f2)`` draws the band edges,
    and ``pulse=True`` marks the programmed drive on/off spans along the top
    from ``rfsoc_pulse_spec``. The colour limits are picked per mode: percentiles of the plotted
    data (``clip``) for an absolute map, and — because a relative map is
    almost all noise, so any percentile would just track the noise and fill
    the picture with speckle — a robust ±6 sigma for a relative one, which
    leaves the noise near white and saturates anything that really moved.
    ``vmin``/``vmax`` override, ``sharec=False`` gives each panel its own.

    ``xlim=(t0, t1)`` (in ``time_unit``) and ``ylim=(f0, f1)`` (in MHz) zoom
    the VIEW: they crop what is shown and leave the measurement alone — same
    record, same frame grid, same RBW, same FFTs, and the colour scale is
    still taken from the whole panel, not from the corner being looked at.
    Reach for them rather than narrowing ``tlim``/``span_mhz``/``center_mhz``,
    which re-make the heatmap: different frames, different bins, a different
    picture that no longer lines up with the one it came from. The one thing a
    ``ylim`` zoom does change is the display row-reduction below, which
    follows the zoom so the band stays resolved; on an absolute map that can
    nudge the percentile colour limits a dB or two, so pin them with
    ``vmin``/``vmax`` (or fix ``nf_max=``) when the two figures have to carry
    the identical scale. ``clim_zoom=True`` goes the other way and rescales
    the colours to the visible cells only — what you want when the zoom sits
    on a quiet corner that the full-panel scale paints flat, and not
    comparable to the unzoomed figure any more.

    Above ``nf_max`` frequency bins the display is block-reduced by peak
    detect (``nf_reduce="mean"`` to average instead) — the title says by how
    much. ``nf_max=None`` (the default) sets it to about one row per PIXEL of
    the panel, which is what keeps a one-bin line visible on a full-span plot:
    reduce less than that and the line is drawn a fifth of a pixel high and
    antialiases into the background, present in the array and invisible on the
    page. With a ``ylim`` zoom the automatic budget is scaled up by the zoom
    factor, so the visible band is drawn at the resolution the pixels can
    actually show; ``nf_max=`` fixes it by hand. The returned data is always
    the full-resolution array."""
    import matplotlib.pyplot as plt
    specs = C._norm_run_specs(runs, noise=noise, events=events)
    _resolve_events(specs)
    scan_line = _label_scans(specs, label_scan)
    if not specs:
        print("no DDR4 capture matches")
        return
    jobs = [(sp, m) for sp in specs for m in sp["ev"]]
    rel = str(relative).lower()
    if rel not in ("none", "median", "mean", "first"):
        raise ValueError("relative must be 'none', 'median', 'mean' or 'first'")

    out, kred = [], 1
    for sp, m in jobs:
        f0 = lo_hz(sp["run"], lo_mhz)
        try:
            sg = spectrogram(sp["run"], m, lo=f0, rbw_hz=rbw_khz * 1e3,
                             nframes=nframes, navg=navg, window=window,
                             sideband=sideband, average=average, tlim=tlim,
                             time_unit=time_unit)
        except (FileNotFoundError, ValueError) as e:
            print(f"[spectrogram] RID {sp['rid']} {m['npz']}: {e}")
            continue
        lab = (f"{sp['label']} · {C._event_label(m['npz'])}"
               + (" [bg]" if sp["noise"] else ""))
        out.append({"rid": sp["rid"], "event": C._event_number(m["npz"]),
                    "label": lab, "noise": sp["noise"], "run": sp["run"], **sg})
    if not out:
        print("[spectrogram] nothing to plot")
        return
    n = len(out)

    # a full-span capture is nframes x nperseg cells — 200 x 16632 — and the
    # panel is ~230 px tall. Left alone, a one-bin drive line is drawn 0.19 px
    # high and antialiases into the background: the level is in the array and
    # invisible on the page. Reduce to about one row per PIXEL instead, so that
    # the peak detect below has somewhere to put its peak.
    fsz = figsize or (10.5, max(3.0, 2.3 * n))
    if nf_max is None:
        nf_max = int(np.clip(fsz[1] / n * plt.rcParams["figure.dpi"] * 0.78,
                             120, 2000))
        # a ylim zoom still DRAWS every row — it just crops the view — so the
        # pixel budget above would buy detail inside the band only in
        # proportion to the slice of the panel it covers. Spend it on what is
        # visible instead: same data in, more rows where they can be seen.
        if ylim is not None:
            full = ((out[0]["f"][-1] - out[0]["f"][0]) / 1e6
                    if span_mhz is None else float(span_mhz))
            vis = abs(float(ylim[1]) - float(ylim[0]))
            if 0 < vis < full:
                nf_max = int(min(nf_max * full / vis, 8000))

    # crop -> reduce -> to dB, in that order: cropping first is what makes the
    # reduction unnecessary on a zoomed plot, and reducing before the dB keeps
    # the peak detect a peak in POWER
    crop_c = f0 if center_mhz is None else center_mhz * 1e6
    for o in out:
        fc, pc = _crop(o["f"], o["P"].T, crop_c,
                       None if span_mhz is None else span_mhz * 1e6)
        fr, Pr, kred = _reduce_f(fc, np.ascontiguousarray(pc.T), nf_max, nf_reduce)
        D = _db(Pr, db_ref, dbm_offset)
        if rel in ("median", "mean"):
            D = D - (np.nanmedian(D, 0) if rel == "median" else np.nanmean(D, 0))
        elif rel == "first":
            D = D - D[0]
        o["f_plot"], o["D"] = fr, D

    if cmap is None:
        cmap = "magma" if rel == "none" else "RdBu_r"
    lo_c, hi_c = (clip or (0, 100))

    def _clim(D):
        """colour limits for one panel's dB array.

        Percentiles are right for an ABSOLUTE map, where the passband shape
        fills the range. They are wrong for a relative one: there almost every
        cell is noise, so any percentile tracks the noise spread and repaints
        the whole map as speckle however clean the data is — the better the
        averaging, the tighter the scale and the louder the speckle. Scale that
        one off a ROBUST sigma instead, so noise stays near white and only a
        real change takes colour."""
        D = D[np.isfinite(D)]
        if rel == "none":
            return np.percentile(D, lo_c), np.percentile(D, hi_c)
        sig = 1.4826 * np.median(np.abs(D - np.median(D)))
        a = max(6.0 * sig, 1.0)
        return -a, a

    ts = C._unit_scale("s", time_unit)

    def _cdata(o):
        """the cells one panel's colour scale is taken from.

        The whole panel by default — that is what keeps a zoomed figure on the
        same scale as the unzoomed one, so a colour still means the same level
        in both. ``clim_zoom`` narrows it to the cells the zoom shows."""
        D = o["D"]
        if not clim_zoom:
            return D.ravel()
        if xlim is not None:
            k = ((o["t"] * ts >= min(xlim)) & (o["t"] * ts <= max(xlim)))
            if k.any():
                D = D[k]
        if ylim is not None:
            k = ((o["f_plot"] / 1e6 >= min(ylim))
                 & (o["f_plot"] / 1e6 <= max(ylim)))
            if k.any():
                D = D[:, k]
        return D.ravel()

    if sharec:
        lim = _clim(np.concatenate([_cdata(o) for o in out]))
    with C._rc(big_font=big_font):
        if ax is None:
            fig, axs = plt.subplots(n, 1, sharex=True, sharey=True,
                                    constrained_layout=True, squeeze=False,
                                    figsize=fsz)
            axs = list(axs[:, 0])
        else:
            fig, axs = ax.figure, [ax] * n
        im = None
        for a, o in zip(axs, out):
            if not sharec:
                lim = _clim(_cdata(o))
            im = a.pcolormesh(o["t"] * ts, o["f_plot"] / 1e6, o["D"].T,
                              cmap=cmap, shading="auto", rasterized=True,
                              vmin=lim[0] if vmin is None else vmin,
                              vmax=lim[1] if vmax is None else vmax)
            a.set_ylabel("RF [MHz]")
            # above the panel, not inside it: a label box floating over the
            # data will sooner or later sit exactly on the feature being
            # looked for — as it did on the drive bursts of a 30 ms capture
            a.set_title(o["label"], loc="left", pad=12.0 if pulse else 3.0,
                        fontsize=max(9, plt.rcParams["font.size"] - 3),
                        color="0.25")
            if band_mhz is not None:
                # a band edge outside the cropped span would stretch the y axis
                # and leave a white strip where there is no data — draw only
                # the edges that fall inside it
                ylo, yhi = o["f_plot"][0] / 1e6, o["f_plot"][-1] / 1e6
                for fx in band_mhz:
                    if ylo <= fx <= yhi:
                        a.axhline(fx, color="0.85" if rel == "none" else "0.25",
                                  lw=1.0, ls=(0, (4, 3)), alpha=.8)
            if pulse:
                try:
                    ons = windows_from_pulse(o["run"], phase="on",
                                             time_unit=time_unit)
                except (ValueError, KeyError):
                    ons = []
                # the marks are drawn unclipped so they sit ON the top spine;
                # that also lets a pulse train longer than the plotted slice
                # stretch the x axis, so pin the limits back to the data
                xl = (o["t"][0] * ts, o["t"][-1] * ts)
                for w in ons:
                    if w[1] < xl[0] or w[0] > xl[1]:
                        continue
                    # in axes-fraction y just above the spine, so the marks
                    # neither cover the data nor land on the panel title
                    a.plot([max(w[0], xl[0]), min(w[1], xl[1])], [1.035, 1.035],
                           transform=a.get_xaxis_transform(), color="tab:green",
                           lw=3.5, solid_capstyle="butt", clip_on=False,
                           zorder=5)
                a.set_xlim(*xl)
            # last, so it wins over the pulse overlay pinning the x axis back
            # to the data above
            if xlim is not None:
                a.set_xlim(*xlim)
            if ylim is not None:
                a.set_ylim(*ylim)
        axs[-1].set_xlabel(f"time in capture [{C._TIME_UNIT_LABEL[time_unit]}]")
        unit = ("dB re its own " + rel if rel != "none"
                else ("dBm" if dbm else "dB re 1 count"))
        fig.colorbar(im, ax=axs, label=unit, pad=0.015, aspect=max(14, 12 * n))
        if title is None:
            title = (f"Spectrum vs time — RBW {out[0]['rbw']/1e3:.2f} kHz, "
                     f"{len(out[0]['t'])} frames of {out[0]['dt']*1e3:.3f} ms"
                     + (f", {out[0]['nseg']} avg/frame" if out[0]["nseg"] > 1 else "")
                     + (f", {kred}-bin peak detect" if kred > 1 and
                        nf_reduce == "max" else
                        f", {kred}-bin mean" if kred > 1 else "")
                     + (f" — zoom {xlim[0]:g}-{xlim[1]:g} "
                        f"{C._TIME_UNIT_LABEL[time_unit]}" if xlim is not None else "")
                     + (f"{',' if xlim is not None else ' — zoom'} "
                        f"{ylim[0]:g}-{ylim[1]:g} MHz" if ylim is not None else "")
                     + (", colour scaled to the zoom" if clim_zoom
                        and (xlim is not None or ylim is not None) else ""))
        import textwrap
        fig.suptitle(_with_scan(textwrap.fill(title, 78), scan_line))
    return (axs, out) if return_data else axs


def _truncate_cmap(cmap, lo=0.06, hi=0.88, n=256):
    """the middle of a colour map, as a colour map.

    Sequential maps are built to end at or near white (magma, inferno) or at a
    bright yellow (viridis, plasma) — fine as a heatmap fill, where the cell
    behind is the reference, and bad as a LINE colour on a white page, where
    the last curves drawn simply vanish. Dropping the extreme ends keeps the
    ramp monotone and every curve visible."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    base = plt.get_cmap(cmap)
    return LinearSegmentedColormap.from_list(
        f"{base.name}_trunc", base(np.linspace(lo, hi, n)))


def _frame_phase_mask(run, t, phase, guard_us=0.0):
    """which frame centre times ``t`` [s] fall in the pulse ON (or OFF) spans."""
    wins = windows_from_pulse(run, phase=phase, guard_us=guard_us, time_unit="s")
    keep = np.zeros(len(t), bool)
    for a, b in wins:
        keep |= (t >= a) & (t <= b)
    return keep


def plot_spectra_vs_time(runs, events=None, noise=None, lo_mhz=None,
                         rbw_khz=50.0, nframes=40, navg=0, span_mhz=None,
                         center_mhz=None, band_mhz=None, window="hann",
                         sideband=-1, average="mean", tlim=None, time_unit="ms",
                         phase=None, guard_us=0.0, relative="none", db_ref=1.0,
                         dbm_offset=None, dbm=True, cmap="viridis",
                         cmap_range=(0.06, 0.88), offset_db=0.0,
                         lw=0.9, alpha=0.9, nf_max=4000, nf_reduce="max",
                         figsize=None, big_font=True, ylim=None, title=None,
                         label_scan=False, ax=None, return_data=False):
    """Every frame's spectrum as its own curve, coloured by when it was taken.

    The same data as :func:`plot_spectrogram`, read the other way round: the
    heatmap is better at *finding* the time a thing changed, this is better at
    *reading levels off* it, because a curve has a y axis in dB and a heatmap
    only has a colour. Use it once the heatmap has told you where to look.

    ``nframes`` is deliberately small here (40, against the heatmap's 200): one
    curve per frame, and past ~60 curves on one axes the early ones are buried
    whatever the colour map does. ``offset_db`` fans them out instead — a
    negative value steps each successive curve down the page, the classic
    stacked waterfall, at the cost of the shared y scale.

    ``phase="on"`` / ``"off"`` keeps only the frames whose centre falls inside
    a drive-on (or drive-off) span of ``rfsoc_pulse_spec``, with ``guard_us``
    trimmed off both ends of each span. Without it a gated run interleaves two
    completely different spectra along one colour ramp and neither is legible;
    with it you get the trend WITHIN one phase, which is usually the question.

    The colour map is sequential — time is a magnitude, so it gets a
    light-to-dark ramp and a colourbar in ``time_unit``, never a categorical
    palette. ``cmap_range`` trims its ends (the near-white end of magma, the
    bright yellow end of viridis) so that no curve disappears into the page;
    pass ``(0, 1)`` for the untrimmed map. Everything else (``rbw_khz``, ``navg``, ``relative``,
    ``span_mhz``/``center_mhz``, ``band_mhz``, ``nf_max``) means what it does
    in :func:`plot_spectrogram`."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    specs = C._norm_run_specs(runs, noise=noise, events=events)
    _resolve_events(specs)
    scan_line = _label_scans(specs, label_scan)
    if not specs:
        print("no DDR4 capture matches")
        return
    rel = str(relative).lower()
    if rel not in ("none", "median", "mean", "first"):
        raise ValueError("relative must be 'none', 'median', 'mean' or 'first'")

    out, kred, f0 = [], 1, None
    for sp in specs:
        for m in sp["ev"]:
            f0 = lo_hz(sp["run"], lo_mhz)
            try:
                sg = spectrogram(sp["run"], m, lo=f0, rbw_hz=rbw_khz * 1e3,
                                 nframes=nframes, navg=navg, window=window,
                                 sideband=sideband, average=average, tlim=tlim,
                                 time_unit=time_unit)
            except (FileNotFoundError, ValueError) as e:
                print(f"[spectra] RID {sp['rid']} {m['npz']}: {e}")
                continue
            if phase:
                keep = _frame_phase_mask(sp["run"], sg["t"], phase, guard_us)
                if not keep.any():
                    print(f"[spectra] RID {sp['rid']} {C._event_label(m['npz'])}: "
                          f"no frame centre lands in a {phase!r} span — raise "
                          f"nframes so the frames are shorter than the spans")
                    continue
                if keep.sum() < len(keep):
                    sg["t"], sg["P"] = sg["t"][keep], sg["P"][keep]
            out.append({"rid": sp["rid"], "event": C._event_number(m["npz"]),
                        "label": f"{sp['label']} · {C._event_label(m['npz'])}"
                                 + (" [bg]" if sp["noise"] else ""),
                        "noise": sp["noise"], **sg})
    if not out:
        print("[spectra] nothing to plot")
        return

    for o in out:
        fc, pc = _crop(o["f"], o["P"].T, f0 if center_mhz is None else center_mhz * 1e6,
                       None if span_mhz is None else span_mhz * 1e6)
        fr, Pr, kred = _reduce_f(fc, np.ascontiguousarray(pc.T), nf_max, nf_reduce)
        D = _db(Pr, db_ref, dbm_offset)
        if rel in ("median", "mean"):
            D = D - (np.nanmedian(D, 0) if rel == "median" else np.nanmean(D, 0))
        elif rel == "first":
            D = D - D[0]
        o["f_plot"], o["D"] = fr, D

    ts = C._unit_scale("s", time_unit)
    tlo = min(o["t"][0] for o in out) * ts
    thi = max(o["t"][-1] for o in out) * ts
    n = len(out)
    with C._rc(big_font=big_font):
        if ax is None:
            fig, axs = plt.subplots(n, 1, sharex=True, sharey=True,
                                    constrained_layout=True, squeeze=False,
                                    figsize=figsize or (10.5, max(4.2, 3.4 * n)))
            axs = list(axs[:, 0])
        else:
            fig, axs = ax.figure, [ax] * n
        norm = plt.Normalize(tlo, thi)
        sm = plt.cm.ScalarMappable(norm=norm,
                                   cmap=_truncate_cmap(cmap, *cmap_range))
        for a, o in zip(axs, out):
            x = o["f_plot"] / 1e6
            # one LineCollection instead of nframes ax.plot() calls: 40 curves
            # of a few thousand points each is where per-line artists start to
            # cost more than the transform
            segs = [np.column_stack([x, o["D"][k] + k * offset_db])
                    for k in range(len(o["t"]))]
            lc = LineCollection(segs, colors=sm.to_rgba(o["t"] * ts),
                                linewidths=lw, alpha=alpha)
            a.add_collection(lc)
            a.set_xlim(x[0], x[-1])
            a.autoscale_view(scalex=False)
            a.grid(alpha=.3)
            unit = ("dB re its own " + rel if rel != "none"
                    else ("Power (dBm)" if dbm else "power in RBW [dB re 1 count]"))
            a.set_ylabel(unit + (" + offset" if offset_db else ""))
            a.set_title(o["label"], loc="left", pad=3.0,
                        fontsize=max(9, plt.rcParams["font.size"] - 3),
                        color="0.25")
            if band_mhz is not None:
                a.axvspan(band_mhz[0], band_mhz[1], color="0.45", alpha=.10,
                          lw=0, zorder=0.5)
                for fx in band_mhz:
                    a.axvline(fx, color="0.35", lw=1.0, ls=(0, (4, 3)), alpha=.75,
                              zorder=0.6)
            if ylim is not None:
                a.set_ylim(*ylim)
        axs[-1].set_xlabel("RF frequency [MHz]")
        fig.colorbar(sm, ax=axs, pad=0.015, aspect=max(16, 14 * n),
                     label=f"time in capture [{C._TIME_UNIT_LABEL[time_unit]}]")
        if title is None:
            nt = len(out[0]["t"])
            title = (f"Spectrum vs time — {nt} curve(s), RBW "
                     f"{out[0]['rbw']/1e3:.2f} kHz, {out[0]['dt']*1e3:.3f} ms "
                     f"per frame"
                     + (f", {out[0]['nseg']} avg/frame" if out[0]["nseg"] > 1 else "")
                     + (f", drive {phase.upper()} only" if phase else "")
                     + (f", offset {offset_db:g} dB/curve" if offset_db else ""))
        import textwrap
        fig.suptitle(_with_scan(textwrap.fill(title, 78), scan_line))
    return (axs, out) if return_data else axs


# --------------------------------------------------------------------------- #
#  band filter  ->  back to the time domain
# --------------------------------------------------------------------------- #
def _apply_mask(Z, fs, f1, f2, taper):
    """zero everything outside ``[f1, f2]`` in place, with raised-cosine edges
    ``taper`` Hz wide (a hard rectangle rings badly once transformed back).

    Works on FFT bin indices — negative frequencies simply wrap — so nothing
    the length of the record is allocated besides ``Z`` itself."""
    n = Z.size
    k = lambda f: int(np.round(f * n / fs))
    k1, k2 = k(f1), k(f2)
    kt = max(0, int(round(taper * n / fs)))
    a, b = (k1 - kt) % n, (k2 + kt) % n          # first/last bin kept
    if a <= b:
        Z[:a] = 0
        Z[b + 1:] = 0
    else:                                        # the kept band wraps around
        Z[b + 1:a] = 0
    if kt:
        x = np.arange(1, kt + 1, dtype=np.float32) / (kt + 1)
        ramp = (0.5 * (1 - np.cos(np.pi * x))).astype(np.float32)
        Z[np.arange(k1 - kt, k1) % n] *= ramp
        Z[np.arange(k2 + 1, k2 + kt + 1) % n] *= ramp[::-1]
    return Z


def band_filter(z, fs, band_hz, lo=0.0, sideband=-1, taper_frac=0.05,
                workers=-1, overwrite=False):
    """Zero everything outside ``band_hz`` (an RF ``(f1, f2)``) and transform
    back: ``ifft(fft(z) · mask)``.

    The mask is built on the baseband grid the RF band maps to, with
    raised-cosine edges ``taper_frac`` of the bandwidth wide so the filtered
    time series does not ring. Returns the complex band-limited record, which
    may be a few thousand samples shorter than ``z`` (the length is trimmed to
    one the FFT likes — see the note in the code)."""
    from scipy import fft as sfft
    f1 = (float(band_hz[0]) - lo) * (1 if sideband > 0 else -1)
    f2 = (float(band_hz[1]) - lo) * (1 if sideband > 0 else -1)
    f1, f2 = min(f1, f2), max(f1, f2)
    if f2 <= -fs / 2 or f1 >= fs / 2:
        raise ValueError(f"band {np.array(band_hz)/1e6} MHz is outside "
                         f"{(lo - fs/2)/1e6:g}–{(lo + fs/2)/1e6:g} MHz")
    # a capture length with a large prime factor sends pocketfft down the
    # Bluestein path: several times the memory and the time for the same
    # answer. Trimming the last few thousand samples to an FFT-friendly
    # length costs microseconds of record and avoids all of it.
    n = len(z)
    try:
        nfast = int(sfft.prev_fast_len(n))
    except AttributeError:                     # scipy < 1.15
        nfast = n
        while nfast > 16 and int(sfft.next_fast_len(nfast)) != nfast:
            nfast -= 1
    if nfast < n:
        if (n - nfast) / n > 1e-3:
            print(f"[band] trimming {n - nfast} of {n} samples "
                  f"({(n-nfast)/n*100:.2f} %) for an FFT-friendly length")
        z = z[:nfast]
    Z = sfft.fft(z, workers=workers, overwrite_x=overwrite)
    _apply_mask(Z, fs, f1, f2, taper_frac * max(f2 - f1, 1.0))
    return sfft.ifft(Z, overwrite_x=True, workers=workers)


def plot_band_filtered(runs, band_mhz, noise=None, events=None, lo_mhz=None,
                       sideband=-1, taper_frac=0.05, tlim=None, time_unit="ms",
                       n_points=4000, decimation=None, envelope=True, db=False,
                       power=False, db_ref=1.0, dbm_offset=None, dbm=True,
                       show_raw=False,
                       split=True, figsize=None, ylim=None, autoscale=False,
                       lw=1.2, big_font=True, cmap=None, color_by="auto",
                       noise_color=NOISE_COLOR, noise_lw=None, noise_alpha=None,
                       noise_on_top=False, noise_average=True,
                       noise_stat="mean", noise_events=None,
                       show_drive=False, drive_mhz=None, drive_kw=None,
                       ax=None, legend_loc="best", title=None, label_scan=False,
                       return_data=False):
    """Keep only ``band_mhz=(f1, f2)`` of the RF spectrum, transform back, and
    plot the time-domain magnitude ``|v(t)|`` of what is left.

    This is the companion to :func:`plot_rf_spectrum`: pick the band there,
    filter with it here. Out-of-band noise — which is most of the 552.96 MHz
    the capture covers — disappears, so a burst inside the band stands out
    much further above the floor than it does in the raw ``|I,Q|``.

    Only what survives the band is drawn. ``show_raw=True`` adds the
    unfiltered ``|I,Q|`` back in grey on a twin right axis, for scale — off by
    default, because that trace is an order of magnitude above the in-band one,
    needs an axis of its own and clutters the panel the filter was meant to
    clean up. ``split=True`` (default) gives each capture its own panel, sized
    like the zoom figure of :func:`sa_rfsoc_corr.plot_ddr4_events_bgsub` — one
    panel per event, each autoscaled to itself; ``split=False`` overlays them
    on one axes.

    ``noise=<rid>`` is a REFERENCE, not one more event: by default every
    capture of the background run is filtered through the same band and
    collapsed into ONE curve (``noise_stat="mean"``, ``"median"`` for the
    robust version) with a grey ±1σ band around it, and that same curve is
    repeated in EVERY panel, behind the signal. Otherwise each background
    capture becomes its own panel and the "background" changes from event to
    event, which makes the panels impossible to compare — the whole point of
    the background is that it is the same level in all of them.
    ``noise_average=False`` goes back to one panel per background capture.

    Display sampling (``n_points``/``decimation``/``envelope``) works as in the
    other DDR4 plots: the filtered magnitude is binned to a min–max envelope
    with the mean drawn on top, so a 55 M-sample record renders honestly.
    ``decimation`` is coarsened (with a message) when it would leave more than
    :data:`MAX_TRACE_POINTS` points in one capture's trace. By default the y axis takes in the whole envelope, whose spikes can flatten
    the mean curve; ``autoscale=True`` scales every panel's y axis to its own
    mean curve(s) — the signal's and the background's — and lets the envelope
    run off the edges. An explicit ``ylim`` still wins.

    ``show_drive`` shades the drive-ON spans behind every signal panel, so an
    in-band burst can be read against when the drive was actually on:
    ``True``/``"measured"`` finds them in each capture with
    :func:`drive_windows` (at ``drive_mhz``, default the run's ``pulse_freq``,
    with this call's ``lo_mhz``/``sideband``; ``drive_kw`` passes anything else
    on, e.g. ``{"step_us": 2, "quiet": True}``), ``"programmed"`` draws the
    spans the config asked for (:func:`windows_from_pulse`). The spans are
    returned per trace as ``"drive_on"``, in ``time_unit``. Exactly
    ``"measured"`` also plots the drive FREQUENCY measured from its crosstalk
    (:func:`drive_frequency`, frames ``drive_kw["frame_us"]``, default 10 us)
    on a right axis, returned per trace as ``"drive_f"``.

    ``power=True`` plots the in-band POWER ``|v(t)|²`` [counts²] instead of
    the voltage magnitude (:func:`plot_band_power` is the shortcut). Each
    display bin then shows the mean power over its samples — not the square of
    the mean ``|v|`` — and the background reference is averaged in power too,
    so the curve is the actual power level. With ``db=True`` it is
    ``10·log10|v|²`` in dBm on the same scale as :func:`plot_rf_spectrum`: a
    pure tone reads the same level here as its peak there. The traces then
    also carry ``"power_mean"`` and ``"power_peak"`` (counts²)."""
    import matplotlib.pyplot as plt
    drive_mode = (None if not show_drive else
                  "programmed" if str(show_drive).lower().startswith("prog")
                  else "measured")
    # the drive FREQUENCY on a right axis only for show_drive="measured"
    drive_freq = isinstance(show_drive, str) and show_drive.lower() == "measured"
    specs = C._norm_run_specs(runs, noise=noise, events=events)
    _resolve_events(specs, noise_events, what="band")
    scan_line = _label_scans(specs, label_scan)
    if not specs:
        print("no DDR4 capture matches")
        return
    for sp in specs:
        if sp["noise"] and len(sp["ev"]) > 3 and noise_events is None:
            print(f"[band] RID {sp['rid']}: filtering {len(sp['ev'])} background "
                  f"capture(s) — pass noise_events=[…] to use fewer")
    sig = [sp for sp in specs if not sp["noise"]]
    per_event = (color_by == "event" or (color_by == "auto" and len(sig) <= 1))
    if per_event:
        pal = _sig_colors(sum(len(sp["ev"]) for sp in sig), cmap)
        i = 0
        for sp in sig:
            sp["colors"] = pal[i:i + len(sp["ev"])]
            i += len(sp["ev"])
    else:
        for sp, col in zip(sig, _sig_colors(len(sig), cmap)):
            sp["colors"] = C._shades(sp["color"] or col, len(sp["ev"]))
    for sp in specs:
        if sp["noise"]:
            sp["colors"] = _bg_colors(noise_color, max(1, len(sp["ev"])))

    def _y(a):
        if not db:
            return np.asarray(a)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(np.asarray(a) > 0, a, np.nan)
            # |v|^2 scales like the spectrum: 20 log|v| == 10 log|v|^2
            return ((10 * np.log10(a / db_ref ** 2) if power
                     else 20 * np.log10(a / db_ref)) + _offset(dbm_offset))

    s_to_disp = 1e6 * C._unit_scale("us", time_unit)     # seconds -> display unit
    band_hz = (float(band_mhz[0]) * 1e6, float(band_mhz[1]) * 1e6)

    traces, bg_stack, bg_t, bg_runs = [], [], None, []
    warned_dec = False
    for sp in specs:
        f0 = lo_hz(sp["run"], lo_mhz)
        ref_only = sp["noise"] and noise_average   # folded into the reference
        if ref_only:
            bg_runs.append(sp["label"])
        for m, col in zip(sp["ev"], sp["colors"]):
            try:
                zs, fs, t0s = load_iq_windows(sp["run"], m, tlim=tlim,
                                              time_unit=time_unit)
            except (FileNotFoundError, ValueError) as e:
                print(f"[band] RID {sp['rid']} {m['npz']}: {e}")
                continue
            # share the point budget across the windows, then stitch the
            # envelopes with a NaN so the line breaks over the skipped time
            npw = max(200, n_points // len(zs))
            # a decimation finer than MAX_TRACE_POINTS per capture keeps the
            # whole filtered record (55 M samples -> ~1 GB of t/y per trace,
            # held in the result AND in the plotted line): a few runs of that
            # exhaust the RAM and the OOM killer takes the kernel with it
            dec = decimation
            if dec:
                need = int(np.ceil(sum(len(z) for z in zs) / MAX_TRACE_POINTS))
                if dec < need:
                    if not warned_dec:
                        print(f"[band] decimation={decimation} coarsened to "
                              f"{need} samples/bin: at most {MAX_TRACE_POINTS} "
                              f"points per capture (S.MAX_TRACE_POINTS), "
                              f"narrow tlim for finer time resolution")
                        warned_dec = True
                    dec = need
            rawp, tp, lop, hip, mp = [], [], [], [], []
            ssq, nsamp, peak = 0.0, 0, 0.0
            for z, t0 in zip(zs, t0s):
                if show_raw and not ref_only:   # bin it first, then free the copy
                    raw = np.abs(z)
                    if power:
                        raw *= raw
                    rawp.append(_envelope_fs(raw, fs, t0, npw, step=dec))
                    del raw
                y = np.abs(band_filter(z, fs, band_hz, lo=f0, sideband=sideband,
                                       taper_frac=taper_frac, overwrite=True))
                if power:
                    y *= y                      # |v|^2, binned as power
                e = _envelope_fs(y, fs, t0, npw, step=dec)
                tp.append(e[0]); lop.append(e[1]); hip.append(e[2]); mp.append(e[3])
                ssq += (float(np.sum(y, dtype=np.float64)) if power
                        else float(np.sum(y.astype(np.float64) ** 2)))
                nsamp += y.size
                peak = max(peak, float(y.max()))
                del y
            del zs
            rawb = None if not rawp else tuple(
                _stitch([r[i] for r in rawp]) for i in range(4))
            tb, lo_e, hi_e, mean = (_stitch(tp), _stitch(lop),
                                    _stitch(hip), _stitch(mp))
            if ref_only:
                # one reference for the whole background run: keep this
                # capture's mean, average across captures once they are all in
                if bg_t is None:
                    bg_t = tb
                bg_stack.append(mean if len(tb) == len(bg_t)
                                else np.interp(bg_t, tb, mean))
                continue
            drive_on, drive_f = None, None
            if drive_mode and not sp["noise"]:
                drive_on = _drive_spans(sp["run"], m, drive_mode, drive_mhz,
                                        lo_mhz, sideband, time_unit, drive_kw)
            if drive_freq and not sp["noise"]:
                dkw = drive_kw or {}
                try:
                    drive_f = drive_frequency(
                        sp["run"], m, f_drive_mhz=drive_mhz, lo=dkw.get("lo", lo_mhz),
                        sideband=dkw.get("sideband", sideband),
                        frame_us=dkw.get("frame_us", 10.0),
                        spans=drive_on if drive_mode == "measured" else None,
                        time_unit=time_unit)
                except (ValueError, KeyError, FileNotFoundError) as e:
                    print(f"[band] RID {sp['rid']}: no drive frequency — {e}")
            traces.append({"rid": sp["rid"], "event": C._event_number(m["npz"]),
                           "drive_on": drive_on, "drive_f": drive_f,
                           "label": f"{sp['label']} · {C._event_label(m['npz'])}"
                                    + (" [bg]" if sp["noise"] else ""),
                           "color": col, "noise": sp["noise"],
                           "t": tb * s_to_disp, "lo": lo_e, "hi": hi_e,
                           "mean": mean, "rms": float(np.sqrt(ssq / nsamp)),
                           "peak": float(np.sqrt(peak)) if power else peak,
                           "power_mean": ssq / nsamp,
                           "power_peak": peak if power else peak ** 2,
                           "raw": None if rawb is None
                                  else (rawb[0] * s_to_disp, rawb[3], rawb[2])})

    bgref = None
    if bg_stack:
        rows = np.vstack(bg_stack)
        mid = (np.nanmedian(rows, 0) if str(noise_stat).startswith("med")
               else np.nanmean(rows, 0))
        bgref = {"t": bg_t * s_to_disp, "y": mid, "sd": np.nanstd(rows, 0),
                 "n": int(rows.shape[0]), "stat": noise_stat,
                 "label": f"{' + '.join(dict.fromkeys(bg_runs))} · {noise_stat}"
                          f" ± 1σ of {rows.shape[0]} capture(s) [bg]"}
    if not traces:
        if bgref is None:
            print("[band] nothing to plot")
            return
        # only background runs were given — draw the reference as the trace
        traces.append({"rid": None, "event": None, "label": bgref["label"],
                       "color": noise_color, "noise": True, "t": bgref["t"],
                       "lo": bgref["y"] - bgref["sd"],
                       "hi": bgref["y"] + bgref["sd"], "mean": bgref["y"],
                       "rms": float(np.sqrt(np.nanmean(bgref["y"]) if power
                                            else np.nanmean(bgref["y"] ** 2))),
                       "peak": float(np.sqrt(np.nanmax(bgref["y"])) if power
                                     else np.nanmax(bgref["y"])),
                       "power_mean": float(np.nanmean(bgref["y"]) if power
                                           else np.nanmean(bgref["y"] ** 2)),
                       "power_peak": float(np.nanmax(bgref["y"]) if power
                                           else np.nanmax(bgref["y"]) ** 2),
                       "raw": None,
                       "drive_on": None, "drive_f": None})
        bgref = None

    n = len(traces)
    with C._rc(big_font=big_font):
        if ax is not None:
            axes = [ax] * n
            fig = ax.figure
        elif split and n > 1:
            fig, axs = plt.subplots(n, 1, sharex=True, sharey=False,
                                    constrained_layout=True,
                                    figsize=figsize or (10.5, max(2.6, 1.55 * n)))
            axes = list(np.atleast_1d(axs))
        else:
            fig, a0 = plt.subplots(constrained_layout=True,
                                   figsize=figsize or (10.5, 5.8))
            axes = [a0] * n
        one = len({id(a) for a in axes}) == 1
        raw_ax, drive_ax = [], []
        drive_drawn = set()
        means = {}                    # id(axes) -> (axes, [mean curves drawn])
        for i, (a, tr) in enumerate(zip(axes, traces)):
            if tr["drive_on"] and id(a) not in drive_drawn:
                # behind everything, and clipped to the trace so a train that
                # outlasts a tlim slice does not stretch the x axis
                drive_drawn.add(id(a))
                t0, t1 = np.nanmin(tr["t"]), np.nanmax(tr["t"])
                first = True
                for u, v in tr["drive_on"]:
                    if v < t0 or u > t1:
                        continue
                    a.axvspan(max(u, t0), min(v, t1), color=DRIVE_COLOR,
                              alpha=.16, lw=0, zorder=0.5,
                              label=(f"drive on ({drive_mode})"
                                     if first and len(drive_drawn) == 1 else None))
                    first = False
            if tr.get("drive_f") is not None and (i == 0 or not one):
                df = tr["drive_f"]
                t0, t1 = np.nanmin(tr["t"]), np.nanmax(tr["t"])
                k = (df["t"] >= t0) & (df["t"] <= t1)
                axf = a.twinx()
                axf.grid(False)
                if raw_ax:            # the raw |I,Q| axis already sits there
                    axf.spines["right"].set_position(("axes", 1.12))
                axf.plot(df["t"][k], df["f_mhz"][k], ".", ms=2.5,
                         color=DRIVE_F_COLOR, zorder=2.8,
                         label="drive frequency (measured, right axis)"
                         if i == 0 else None)
                fk = df["f_mhz"][k]
                if np.isfinite(fk).any():
                    lo_v, hi_v = np.nanmin(fk), np.nanmax(fk)
                    pad = max(0.15 * (hi_v - lo_v), 0.005)
                    axf.set_ylim(lo_v - pad, hi_v + pad)
                axf.ticklabel_format(axis="y", useOffset=False)
                if one or i == n // 2:     # one label, like the left axis
                    axf.set_ylabel("Drive frequency (MHz)", color=DRIVE_F_COLOR)
                axf.tick_params(axis="y", colors=DRIVE_F_COLOR)
                drive_ax.append(axf)
            if bgref is not None and (i == 0 or not one):
                # the SAME reference in every panel, drawn first so the signal
                # sits on top of it: a background that changes from panel to
                # panel is not a background, it is another event
                lo_b = bgref["y"] - bgref["sd"]
                if db:            # a negative edge has no dB — floor the band
                    lo_b = np.maximum(lo_b, bgref["y"] * 1e-2)
                a.fill_between(bgref["t"], _y(lo_b), _y(bgref["y"] + bgref["sd"]),
                               color=NOISE_BAND_COLOR,
                               alpha=.18 if noise_on_top else .30, lw=0,
                               zorder=3.3 if noise_on_top else 1.4)
                means.setdefault(id(a), (a, []))[1].append(_y(bgref["y"]))
                a.plot(bgref["t"], _y(bgref["y"]), color=noise_color,
                       lw=noise_lw or lw * 1.35, ls=(0, (5, 2.5)),
                       alpha=_noise_alpha(noise_alpha, noise_on_top),
                       zorder=3.4 if noise_on_top else 1.6,
                       label=bgref["label"] if i == 0 else None)
            if tr["raw"] is not None and (i == 0 or not one):
                # the raw level is ~15x the in-band one here, so it goes on its
                # own right-hand axis instead of flattening the filtered trace
                rt, rmean, rhi = tr["raw"]
                axr = a.twinx()
                axr.grid(False)
                axr.plot(rt, _y(rmean), color="0.72", lw=max(0.8, lw * 0.8),
                         zorder=1.2,
                         label=(f"raw |I,Q|{'²' if power else ''} (unfiltered, "
                                f"right axis)") if i == 0 else None)
                axr.tick_params(axis="y", colors="0.55",
                                labelsize=max(8, plt.rcParams["ytick.labelsize"] - 3))
                axr.yaxis.set_major_locator(plt.MaxNLocator(3))
                raw_ax.append(axr)
            if envelope:
                a.fill_between(tr["t"], _y(tr["lo"]), _y(tr["hi"]),
                               color=tr["color"], alpha=.22, lw=0, zorder=2)
            means.setdefault(id(a), (a, []))[1].append(_y(tr["mean"]))
            a.plot(tr["t"], _y(tr["mean"]),
                   color=tr["color"],
                   lw=(noise_lw or lw * 1.35) if tr["noise"] else lw,
                   ls=(0, (5, 2.5)) if tr["noise"] else "-",
                   alpha=(_noise_alpha(noise_alpha, noise_on_top)
                          if tr["noise"] else 1.0),
                   zorder=(3.4 if noise_on_top else 3.2) if tr["noise"] else 2.5,
                   label=tr["label"] if one else None)
            if not one:
                a.text(0.988, 0.94, tr["label"], transform=a.transAxes,
                       ha="right", va="top", color=tr["color"], fontweight="bold",
                       fontsize=max(9, plt.rcParams["legend.fontsize"] - 2),
                       bbox=dict(boxstyle="round,pad=0.22", fc="white",
                                 ec="0.8", alpha=.85))
                a.yaxis.set_major_locator(plt.MaxNLocator(4))
            if ylim is not None:
                a.set_ylim(*ylim)
        if autoscale and ylim is None:
            for a, ys in means.values():
                v = np.concatenate([np.ravel(y) for y in ys])
                v = v[np.isfinite(v)]
                if v.size:
                    lo_v, hi_v = float(v.min()), float(v.max())
                    pad = 0.05 * (hi_v - lo_v) or 0.05 * max(abs(hi_v), 1.0)
                    a.set_ylim(lo_v - pad, hi_v + pad)
        for a in (axes[:1] if one else axes):
            a.grid(True)
        h, l = axes[0].get_legend_handles_labels()
        for extra in (raw_ax, drive_ax):
            if extra:
                h2, l2 = extra[0].get_legend_handles_labels()
                h, l = h + h2, l + l2
        if h:
            fs_leg = max(9, plt.rcParams["legend.fontsize"] - 1)
            if one and legend_loc == "best":
                _legend_below(axes[0], h, l, fs_leg, grow=ax is None)
            else:
                axes[0].legend(h, l, loc="upper left", fontsize=fs_leg, framealpha=.85)
        if title is None:
            title = (f"band {band_mhz[0]:g}–{band_mhz[1]:g} MHz kept "
                     f"({(band_hz[1]-band_hz[0])/1e3:.0f} kHz wide), "
                     + ("in-band power vs time" if power
                        else "back to the time domain"))
        import textwrap
        (fig.suptitle if not one else axes[0].set_title)(
            _with_scan(textwrap.fill(title, 78), scan_line),
            fontsize=plt.rcParams["axes.titlesize"])
        axes[-1].set_xlabel(f"time in capture window [{C._TIME_UNIT_LABEL[time_unit]}]")
        if power:
            ylab = (("In-band power [dBm]" if dbm else
                     "10·log10|v|² [dB re 1 count²]")
                    if db else "In-band power (code²)")
        else:
            ylab = (("|v| in band [dBm]" if dbm else "20·log10|v| [dB re 1 count]")
                    if db else "In-band voltage magnitude (code)")
        if one:
            axes[0].set_ylabel(ylab)
        else:
            try:
                fig.supylabel(ylab)
            except AttributeError:
                axes[len(axes) // 2].set_ylabel(ylab)
    return (axes[0], {"traces": traces, "band_hz": band_hz, "background": bgref,
                      "axes": axes, "fig": fig}) if return_data else axes[0]


def plot_band_power(runs, band_mhz, db=True, **kw):
    """In-band POWER ``|v(t)|²`` vs time — :func:`plot_band_filtered` with
    ``power=True``, in dBm by default (``db=False`` for linear counts²).
    Every other option is the same as there.

    ::

        S.plot_band_power(11345, (175.35, 175.45), noise=11338)"""
    return plot_band_filtered(runs, band_mhz, db=db, power=True, **kw)


def analyze(rid, band_mhz=None, events=None, noise=None, lo_mhz=None,
            rbw_khz=10.0, span_mhz=None, center_mhz=None, window="hann",
            sideband=-1, average="mean", dbm_offset=None, dbm=True, db_ref=1.0,
            tlim=None, time_unit="ms", taper_frac=0.05, n_points=4000,
            decimation=None, db=False, band_power=False, show_raw=False,
            split=True, big_font=True, lw=1.2, cmap=None, color_by="auto",
            noise_color=NOISE_COLOR, noise_lw=None, noise_alpha=None,
            noise_on_top=False, noise_average=True, noise_stat="mean",
            noise_events=None, show_drive=False, drive_mhz=None, drive_kw=None,
            label_scan=False, spectrum_ylim=None, band_ylim=None,
            band_autoscale=False, band_envelope=True, figsize=None,
            band_figsize=None, zoom_mhz=None, zoom_khz=None, zoom_mode="panel",
            save=None, prefix=None, dpi=150, quiet=False):
    """**The one call that does everything** — spectrum, band filter, summary.

    Paste-ready notebook example::

        import sys
        sys.path.insert(0, "/home/electron/edes/edes/experiments/analysis")
        import rfsoc_spectrum as S

        out = S.analyze(11345,                    # RID (or .h5 path, or a list)
                        band_mhz=(175.3, 175.5),  # band to keep; omit -> spectrum only
                        rbw_khz=10,               # resolution bandwidth
                        span_mhz=4,               # plotted span around the LO
                        time_unit="ms")

        out["spectra"][0]["f"], out["spectra"][0]["p"]   # RF axis [Hz], power
        out["traces"][0]["t"],  out["traces"][0]["mean"] # filtered |v(t)|

    More of the same::

        # only certain captures: one, a few, or a different set per run
        S.analyze(11345, events=1)                      # just capture 1
        S.analyze(11344, events=[1, 3, 5])              # a handful
        S.analyze([(11344, [1, 2]), (11345, [1])])      # per run
        S.analyze([11344, 11345], events=[1])           # capture 1 of each

        # several runs, one capture each, plus the background spectrum of
        # 11338 averaged over all of ITS captures, in grey on top
        S.analyze([11344, 11345], noise=11338, events=[1],
                  band_mhz=(175.3, 175.5), span_mhz=6, rbw_khz=20)

        # dBm: pin the scale once against the spectrum analyser
        S.set_dbm_calibration(peak_dbm=-52.0, peak_db_counts=-7.8)
        S.analyze(11345, span_mhz=4)                    # y axis now true dBm

        # zoom onto 16.0-16.5 ms of the capture and save the figures
        S.analyze(11345, tlim=(16.0, 16.5), time_unit="ms", rbw_khz=2,
                  span_mhz=1, band_mhz=(175.35, 175.45), save="~/plots")

        # whole spectrum, plus close-ups 200 kHz wide around two lines
        S.analyze(11345, zoom_mhz=[175.4, 176.1], zoom_khz=200)

        # in-band power vs time (dBm) instead of the voltage magnitude
        S.analyze(11345, band_mhz=(175.35, 175.45), band_power=True, db=True)

        # unconjugated mapping (spectrum mirrored about the LO), explicit LO
        S.analyze(11345, lo_mhz=175.7, sideband=+1, span_mhz=4)

    Arguments
    ---------
    ``rid``             an RID, a ``.h5`` path, a loaded run, or a list of them
                        (also ``(rid, events)`` tuples / spec dicts, as in
                        :func:`sa_rfsoc_corr.plot_ddr4_events_multi`).
    ``band_mhz``        ``(f1, f2)`` in MHz. Given, it is shaded on the spectrum
                        AND produces the second figure — the band-filtered
                        ``|v(t)|``. Left out, only the spectrum is drawn.
    ``band_autoscale``  scale each band-filtered panel's y axis to its mean
                        (decimated) curve instead of the faint min–max
                        envelope around it; ``band_ylim`` overrides it.
    ``band_envelope``   ``False`` hides the faint min–max envelope of the
                        band-filtered panels and draws only the decimated
                        (per-bin mean) curve.
    ``band_power``      plot the band-filtered in-band POWER ``|v|²``
                        instead of the voltage ``|v|`` (counts², or dBm with
                        ``db=True`` — same scale as the spectrum).
    ``events``          capture numbers to use (default: every capture).
    ``noise``           RID(s) whose captures give the background. On the
                        spectrum they are averaged (in power) into ONE black
                        dashed trace over every capture of that run —
                        ``noise_events=[…]`` to restrict which,
                        ``noise_stat="median"`` for the robust average,
                        ``noise_average=False`` for one trace per capture.
                        The run need not appear in ``rid``.
    ``events``          which captures to plot: an int, a list, or per run via
                        ``(rid, [events])`` tuples. Default: all of them.
    ``rbw_khz``         resolution bandwidth. ``span_mhz``/``center_mhz`` set
                        the plotted window; leave ``span_mhz`` out and the
                        WHOLE span the sample rate covers is shown, LO ± fs/2
                        (≈ -100.8 … 452.1 MHz here), with the x limits pinned
                        to the data.
    ``dbm``             y axis in dBm (default), offset by :data:`DBM_CAL_DB`
                        or an explicit ``dbm_offset``; ``dbm=False`` labels it
                        dB re 1 count.
    ``noise_on_top``    draw the background curve IN FRONT of the signal
                        traces instead of behind them — what you want when the
                        two nearly coincide and the background is buried.
                        ``noise_alpha`` then defaults to 0.70 so the traces
                        underneath still read through it; set it yourself to
                        override (1.0 = opaque).
    ``noise_color`` / ``noise_lw`` / ``noise_alpha``
                        how loud the background spectra are (they are grey,
                        dashed and drawn on top by default). The signal curves
                        keep the coloured palette, one colour each.
    ``lo_mhz``          override the LO; by default the run's own ``read_freq``
                        (175.7 MHz on this bench). ``sideband=-1`` (default) is
                        the conjugated DDC the readout uses; ``+1``
                        mirrors the spectrum about the LO.
    ``tlim``            analyse only this slice of the capture, in ``time_unit``:
                        one ``(t0, t1)``, or several disjoint windows
                        ``[(a0, a1), (b0, b1), ...]`` pooled into one spectrum.
    ``show_drive``      shade the drive-ON spans behind the band-filtered
                        panels: ``True`` measures them in each capture
                        (:func:`drive_windows` at ``drive_mhz``, default the
                        run's ``pulse_freq``; ``drive_kw`` for its other
                        options), ``"programmed"`` uses the config's spans;
                        ``"measured"`` measures the spans AND plots the drive
                        frequency, from its crosstalk, on a right axis.
    ``zoom_mhz``        close-up(s) of the spectrum around these RF
                        frequencies, ``zoom_khz`` wide (default 40 RBW bins),
                        in a column right of the spectrum —
                        ``zoom_mode="inset"`` puts them inside it instead.
    ``label_scan``      name the scanned parameters (``P_load``, ``Ex``, … — see
                        :func:`scan_params`) of a ``...Scans`` point on the
                        figures: under the title for one RID, in each RID's
                        own label when several are plotted.
    ``save``            a directory: writes ``rf_spectrum_<tag>.png`` and
                        ``band_<f1>-<f2>MHz_<tag>.png`` (``prefix``/``dpi``).
    ``quiet``           suppress the printed summary.

    Everything else is passed through to :func:`plot_rf_spectrum` and
    :func:`plot_band_filtered`.

    Returns a dict with ``ax_spectrum``/``fig_spectrum``, ``ax_zoom`` (the
    close-up axes, if any), ``ax_band``/
    ``fig_band``, the ``spectra`` and ``traces`` data, ``rbw``, ``nseg`` and
    the list of files ``saved``."""
    out = {"ax_spectrum": None, "fig_spectrum": None, "ax_zoom": [],
           "ax_band": None,
           "fig_band": None, "spectra": [], "traces": [], "rbw": None,
           "nseg": None, "band_hz": None, "band_background": None, "saved": []}
    tag = prefix or _tag(rid)

    r = plot_rf_spectrum(rid, noise=noise, events=events, lo_mhz=lo_mhz,
                         rbw_khz=rbw_khz, span_mhz=span_mhz,
                         center_mhz=center_mhz, window=window, sideband=sideband,
                         average=average, tlim=tlim, time_unit=time_unit,
                         db_ref=db_ref, dbm_offset=dbm_offset, dbm=dbm,
                         band_mhz=band_mhz, figsize=figsize, ylim=spectrum_ylim,
                         lw=lw, big_font=big_font, cmap=cmap, color_by=color_by,
                         noise_color=noise_color, noise_lw=noise_lw,
                         noise_alpha=noise_alpha, noise_on_top=noise_on_top,
                         noise_average=noise_average,
                         noise_stat=noise_stat, noise_events=noise_events,
                         zoom_mhz=zoom_mhz, zoom_khz=zoom_khz,
                         zoom_mode=zoom_mode, label_scan=label_scan,
                         return_data=True)
    if r is None:
        return out
    ax, d = r
    out.update(ax_spectrum=ax, fig_spectrum=ax.figure, spectra=d["spectra"],
               rbw=d["rbw"], nseg=d["nseg"], ax_zoom=d["zoom_axes"])
    if not quiet:
        nw = len(_norm_windows(tlim) or [1])
        print(f"\nRF spectrum — RBW {d['rbw']/1e3:.2f} kHz, {d['nseg']} averages"
              + (f" over {nw} time windows" if nw > 1 else ""))
        for s in d["spectra"]:
            p_db = _db(s["p"], db_ref, dbm_offset)
            u = "dBm" if dbm else "dB"
            if not np.any(np.isfinite(p_db)):
                print(f"  {s['label']:28s} no signal (all-zero capture)")
                continue
            k = int(np.nanargmax(p_db))
            print(f"  {s['label']:28s} peak {s['f'][k]/1e6:10.4f} MHz "
                  f"{p_db[k]:7.1f} {u}   floor {np.nanmedian(p_db):7.1f} {u}")

    if band_mhz is not None:
        r2 = plot_band_filtered(rid, band_mhz, noise=noise, events=events,
                                lo_mhz=lo_mhz, sideband=sideband,
                                taper_frac=taper_frac, tlim=tlim,
                                time_unit=time_unit, n_points=n_points,
                                decimation=decimation, envelope=band_envelope,
                                db=db,
                                power=band_power,
                                db_ref=db_ref, dbm_offset=dbm_offset, dbm=dbm,
                                show_raw=show_raw, split=split,
                                figsize=band_figsize, ylim=band_ylim,
                                autoscale=band_autoscale, lw=lw,
                                big_font=big_font, cmap=cmap, color_by=color_by,
                                noise_color=noise_color, noise_lw=noise_lw,
                                noise_alpha=noise_alpha,
                                noise_on_top=noise_on_top,
                                noise_average=noise_average,
                                noise_stat=noise_stat, noise_events=noise_events,
                                show_drive=show_drive, drive_mhz=drive_mhz,
                                drive_kw=drive_kw, label_scan=label_scan,
                                return_data=True)
        if r2 is not None:
            ax2, d2 = r2
            out.update(ax_band=ax2, fig_band=d2["fig"], traces=d2["traces"],
                       band_hz=d2["band_hz"], band_background=d2["background"])
            if not quiet:
                print(f"\nBand {band_mhz[0]:g}–{band_mhz[1]:g} MHz kept "
                      f"({(band_mhz[1]-band_mhz[0])*1e3:.0f} kHz wide)")
                b = d2["background"]
                if b is not None:
                    print(f"  {b['label']:28s} level {np.nanmean(b['y']):8.4g}"
                          f" ± {np.nanmean(b['sd']):.4g}   "
                          f"({'counts²' if band_power else 'counts'})")
                for t in d2["traces"]:
                    if band_power:
                        print(f"  {t['label']:28s} mean power "
                              f"{t['power_mean']:9.4g}   peak "
                              f"{t['power_peak']:9.4g}   (counts²)")
                    else:
                        print(f"  {t['label']:28s} rms {t['rms']:8.3f}   "
                              f"peak {t['peak']:8.2f}   (counts)")

    if save:
        d_out = os.path.expanduser(str(save))
        os.makedirs(d_out, exist_ok=True)
        for fig, name in ((out["fig_spectrum"], f"rf_spectrum_{tag}.png"),
                          (out["fig_band"], None if band_mhz is None else
                           f"band_{band_mhz[0]:g}-{band_mhz[1]:g}MHz_{tag}.png")):
            if fig is not None and name:
                path = os.path.join(d_out, name)
                fig.savefig(path, dpi=dpi)
                out["saved"].append(path)
                if not quiet:
                    print(f"\nsaved {path}")
    return out


def _tag(rid):
    """file-name tag for whatever was passed as ``rid``"""
    items = rid if isinstance(rid, (list, tuple)) else [rid]
    parts = []
    for it in items:
        if C._is_run(it):
            parts.append(str(it["rid"]))
        elif isinstance(it, tuple) and it:
            parts.append(str(it[0]))
        elif isinstance(it, dict):
            parts.append(str(it.get("rid", it.get("run", "run"))))
        else:
            parts.append(os.path.splitext(os.path.basename(str(it)))[0])
    return "_".join(parts) or "run"


def analyze_band(runs, band_mhz, **kw):
    """Back-compatible wrapper around :func:`analyze`; returns
    ``(ax_spectrum, ax_band)``."""
    out = analyze(runs, band_mhz=band_mhz, **kw)
    return out["ax_spectrum"], out["ax_band"]


# --------------------------------------------------------------------------- #
#  ft_v0: the STANDARD frequency-time analysis of a DDR4 run
# --------------------------------------------------------------------------- #
FT_V0_BAND_MHZ = (170.0, 180.0)     # in-band window around the tank (LO 174.5-175.7)


def _w_to(unit):
    """factor W -> ``unit`` (``"W"``, ``"mW"``, ``"uW"``, ``"nW"``, ``"pW"``)."""
    f = {"w": 1.0, "mw": 1e3, "uw": 1e6, "µw": 1e6, "nw": 1e9, "pw": 1e12}
    try:
        return f[str(unit).lower()]
    except KeyError:
        raise ValueError(f"power_unit {unit!r}: use one of W, mW, uW, nW, pW")


def _ft_zoom_window(t, y, zoom_t, zoom_width):
    """the zoom window ``(t0, t1)`` in the trace's time unit: ``zoom_t`` if
    given, else ``zoom_width`` wide centred on the highest bin of ``y``."""
    if zoom_t is not None:
        return float(zoom_t[0]), float(zoom_t[1])
    if not np.any(np.isfinite(y)):
        return float(t[0]), float(t[0]) + zoom_width
    # centre on the highest zoom_width-long running mean, not the single
    # highest bin: in a quiet record that is just the tallest noise spike
    dt = float(np.nanmedian(np.diff(t))) if len(t) > 1 else zoom_width
    nk = int(np.clip(round(zoom_width / dt), 1, len(y)))
    ys = np.convolve(np.nan_to_num(y, nan=float(np.nanmin(y))),
                     np.ones(nk) / nk, mode="same")
    tc = float(t[int(np.argmax(ys))])
    t0 = max(float(np.nanmin(t)), tc - zoom_width / 2)
    t1 = min(float(np.nanmax(t)), t0 + zoom_width)
    return max(float(np.nanmin(t)), t1 - zoom_width), t1


def ft_v0(rid, band_mhz=FT_V0_BAND_MHZ, events=None, noise=None, lo_mhz=None,
          sideband=-1, rbw_khz=10.0, window="hann", tlim=None, time_unit="ms",
          decimation=3000, zoom_t=None, zoom_width=2.0, zoom_decimation=100,
          zoom_span_mhz=None, power_unit="nW", db=False, show_drive=True,
          drive_mhz=None, drive_kw=None, label_scan=True, big_font=True,
          lw=1.0, save=None, prefix=None, dpi=150, quiet=False):
    """**ft_v0 — the standard frequency-time analysis (version 0) of a DDR4 run.**

    One call, two figures::

        import edes.experiments.analysis.rfsoc_spectrum as S
        out = S.ft_v0(12405)                       # every event, defaults below
        out = S.ft_v0(12405, noise=12400, events=[1, 2], zoom_t=(9, 11))

    Figure 1 (frequency):  (1) the FULL spectrum, LO ± fs/2, every event overlaid,
                           the band shaded | (2) the ZOOMED in-band spectrum,
                           ``band_mhz`` plus ``zoom_span_mhz`` around it (default
                           the band ± 20 % of its width).
    Figure 2 (time):       one row per event: (3) the FULL in-band power vs time,
                           ``decimation`` samples per point (3000 = 5.4 us) |
                           (4) the ZOOMED in-band power, ``zoom_decimation``
                           samples per point (100 = 0.18 us) over ``zoom_t``
                           (one window for every event) or, by default, a
                           ``zoom_width``-wide window centred on each event's
                           highest running mean over zoom_width (shaded on the full panel).

    Units: everything on the fixed ADC scale of :func:`counts2_to_w` /
    :func:`counts2_to_dbm` (full scale 32768 counts = 1 V into 50 Ω), so the
    spectra (dBm per RBW bin) and the time traces agree. The time traces are
    LINEAR power in ``power_unit`` (default nW); ``db=True`` plots them in dBm.

    Captures with no data (the fetcher's gap covers the whole record) are
    skipped by :func:`sa_rfsoc_corr._select_events`. ``noise=<rid>`` adds the
    background: one black dashed spectrum (power mean over its captures) and,
    in every time panel, its mean in-band level (black dashed) with a grey ±1σ
    band. ``show_drive`` shades the measured drive-ON spans (``"programmed"``
    for the config's spans, ``False`` for none). ``tlim`` restricts everything
    to one ``(t0, t1)`` window of the capture, in ``time_unit``.

    ``save=<dir>`` writes ``ft_v0_freq_<tag>.png`` and ``ft_v0_time_<tag>.png``.
    Returns ``{"fig_freq", "fig_time", "events": [per-event dict with f, p_dbm,
    t, p, zoom_t, tz, pz, drive_on], "background", "rbw", "unit", "saved"}``."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import plot_ax

    wins = _norm_windows(tlim)
    if wins is not None and len(wins) > 1:
        raise ValueError("ft_v0 takes one tlim window (t0, t1)")
    band_hz = (float(band_mhz[0]) * 1e6, float(band_mhz[1]) * 1e6)
    bw = band_hz[1] - band_hz[0]
    zs_mhz = (bw * 1.4 / 1e6) if zoom_span_mhz is None else float(zoom_span_mhz)
    fc_mhz = (band_hz[0] + band_hz[1]) / 2e6
    k_w = _w_to(power_unit)
    unit = "dBm" if db else power_unit
    to_s = C._unit_scale(time_unit, "s")          # time_unit -> s
    dbm0 = float(counts2_to_dbm(1.0))             # dBm of 1 count^2

    def _pw(counts2):                             # counts^2 -> plotted unit
        w = counts2_to_w(counts2)
        if db:
            with np.errstate(divide="ignore", invalid="ignore"):
                return 10 * np.log10(np.where(w > 0, w, np.nan) / 1e-3)
        return w * k_w

    def _band_power(run, m, lo):
        """|v|^2 in the band (float32 counts^2) and its start time [s]"""
        z, fs, t0 = load_iq(run, m, tlim=tlim, time_unit=time_unit)
        y = band_filter(z, fs, band_hz, lo=lo, sideband=sideband,
                        overwrite=True)
        del z
        p = y.real.astype(np.float32) ** 2 + y.imag.astype(np.float32) ** 2
        return p, fs, t0

    # ---- signal captures ---------------------------------------------------
    specs = [sp for sp in C._norm_run_specs(rid, events=events)]
    _resolve_events(specs, what="ft_v0")
    scan_line = _label_scans(specs, label_scan)
    todo = [(sp, m) for sp in specs for m in sp["ev"]]
    if not todo:
        print("[ft_v0] nothing to analyse")
        return None
    colors = _sig_colors(len(todo))
    evs, rbw, nseg = [], None, None
    for (sp, m), col in zip(todo, colors):
        run = sp["run"]
        lo = lo_hz(run, lo_mhz)
        n_ev = C._event_number(m["npz"])
        lab = f"{sp['label']} · event {n_ev}"
        if not quiet:
            print(f"[ft_v0] {lab}")
        zs, fs, _ = load_iq_windows(run, m, tlim=tlim, time_unit=time_unit)
        sx = spectrum(zs, fs, lo=lo, rbw_hz=rbw_khz * 1e3, window=window,
                      sideband=sideband, quiet=bool(evs))
        del zs
        rbw, nseg = sx["rbw"], sx["nseg"]
        p, fs, t0 = _band_power(run, m, lo)
        t, _, _, mean = _envelope_fs(p, fs, t0, step=int(decimation))
        t = t / to_s
        y = _pw(mean)
        zt = _ft_zoom_window(t, y, zoom_t, zoom_width)
        i0 = max(0, int((zt[0] * to_s - t0) * fs))
        i1 = min(len(p), int(np.ceil((zt[1] * to_s - t0) * fs)))
        tz, _, _, mz = _envelope_fs(p[i0:i1], fs, t0 + i0 / fs,
                                    step=int(zoom_decimation))
        del p
        drive = None
        if show_drive:
            mode = "programmed" if show_drive == "programmed" else "measured"
            kw = {"quiet": True, **(drive_kw or {})}
            drive = _drive_spans(run, m, mode, f_drive_mhz=drive_mhz, lo=lo_mhz,
                                 sideband=sideband, time_unit=time_unit, kw=kw)
        evs.append({"rid": sp["rid"], "event": n_ev, "label": lab,
                    "color": col, "f": sx["f"],
                    "p_dbm": 10 * np.log10(np.where(sx["p"] > 0, sx["p"], np.nan))
                    + dbm0,
                    "t": t, "p": y, "zoom_t": zt, "tz": tz / to_s,
                    "pz": _pw(mz), "drive_on": drive})

    # ---- background --------------------------------------------------------
    bg = None
    if noise is not None:
        try:
            b = background_spectrum(noise, lo_mhz=lo_mhz, rbw_khz=rbw_khz,
                                    sideband=sideband, window=window,
                                    tlim=tlim, time_unit=time_unit)
            levels = []
            for sp in _resolve_events(C._norm_run_specs(noise),
                                      what="ft_v0 background"):
                for m in sp["ev"]:
                    p, fs, t0 = _band_power(sp["run"], m,
                                            lo_hz(sp["run"], lo_mhz))
                    _, _, _, mb = _envelope_fs(p, fs, t0, step=int(decimation))
                    del p
                    levels.append(_pw(mb))
            lv = np.concatenate(levels)
            bg = {"f": b["f"], "p_dbm": 10 * np.log10(b["p"]) + dbm0,
                  "n": b["n"], "level": float(np.nanmean(lv)),
                  "sd": float(np.nanstd(lv)),
                  "label": f"RID {noise} · mean of {b['n']} [bg]"}
        except (ValueError, FileNotFoundError) as e:
            print(f"[ft_v0] background {noise}: {e}")

    tag = prefix or _tag(rid)
    head = (f"RID {tag} · ft_v0 · band {band_mhz[0]:g}–{band_mhz[1]:g} MHz · "
            f"RBW {rbw/1e3:.3g} kHz, {nseg} avg"
            + (f" · t = {_tlim_label(tlim, time_unit)}" if tlim else ""))
    head = _with_scan(head, scan_line)
    out = {"fig_freq": None, "fig_time": None, "events": evs,
           "background": bg, "rbw": rbw, "unit": unit, "saved": []}

    with C._rc(big_font=big_font):
        # ---- figure 1: full spectrum | zoomed in-band spectrum ------------
        fig1, (a1, a2) = plt.subplots(
            1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2, 1]},
            layout="constrained")
        for ax, full in ((a1, True), (a2, False)):
            if bg is not None:
                f, p = bg["f"], bg["p_dbm"]
                if not full:
                    f, p = _crop(f, p, fc_mhz * 1e6, zs_mhz * 1e6)
                plot_ax(ax, f / 1e6, p, "--", color=NOISE_COLOR, lw=1.5,
                        zorder=1, label=bg["label"] if full else None)
            for e in evs:
                f, p = e["f"], e["p_dbm"]
                if not full:
                    f, p = _crop(f, p, fc_mhz * 1e6, zs_mhz * 1e6)
                plot_ax(ax, f / 1e6, p, color=e["color"], lw=lw, zorder=2,
                        label=e["label"] if full else None)
            ax.axvspan(*band_mhz, color="0.85", zorder=0)
            ax.set_xlabel("RF frequency [MHz]")
            ax.set_ylabel("power per RBW bin [dBm]")
            if full:
                f = evs[0]["f"]
                ax.set_xlim(f[0] / 1e6, f[-1] / 1e6)
                ax.set_title("(1) full spectrum")
                ax.legend(fontsize=11, loc="upper right",
                          ncol=1 + len(evs) // 6)
            else:
                ax.set_xlim(fc_mhz - zs_mhz / 2, fc_mhz + zs_mhz / 2)
                ax.set_title(f"(2) in-band, {band_mhz[0]:g}–{band_mhz[1]:g} MHz")
        fig1.suptitle(head, fontsize=14)
        out["fig_freq"] = fig1

        # ---- figure 2: per event, full | zoomed in-band power vs time ------
        n = len(evs)
        fig2, axs = plt.subplots(
            n, 2, figsize=(16, max(4.0, 2.4 * n + 1.2)), squeeze=False,
            gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
        for (af, az), e in zip(axs, evs):
            for ax, t, y, zoom in ((af, e["t"], e["p"], False),
                                   (az, e["tz"], e["pz"], True)):
                if e["drive_on"]:
                    for u, v in e["drive_on"]:
                        ax.axvspan(u, v, color=DRIVE_COLOR, alpha=0.12, lw=0,
                                   zorder=0)
                if bg is not None:
                    ax.axhspan(bg["level"] - bg["sd"], bg["level"] + bg["sd"],
                               color=NOISE_BAND_COLOR, alpha=0.3, lw=0, zorder=1)
                    ax.axhline(bg["level"], color=NOISE_COLOR, ls="--", lw=1.5,
                               zorder=1)
                plot_ax(ax, t, y, color=e["color"], lw=lw, zorder=2)
                if zoom:
                    ax.set_xlim(e["zoom_t"])
                else:
                    ax.axvspan(*e["zoom_t"], color="0.6", alpha=0.35, lw=0,
                               zorder=0)
                    ax.set_xlim(np.nanmin(t), np.nanmax(t))
                    ax.text(0.01, 0.95, e["label"], transform=ax.transAxes,
                            ha="left", va="top", color=e["color"],
                            fontsize=12, fontweight="bold",
                            bbox=dict(fc="w", ec="none", alpha=0.7))
                ax.set_ylabel(f"P [{unit}]")
        axs[0, 0].set_title(f"(3) in-band power, full record "
                            f"({decimation} samples/pt)")
        axs[0, 1].set_title(f"(4) zoom ({zoom_decimation} samples/pt)")
        axs[-1, 0].set_xlabel(f"time in capture [{time_unit}]")
        axs[-1, 1].set_xlabel(f"time in capture [{time_unit}]")
        note = ("drive ON shaded green; " if show_drive else "") + \
            ("background mean ±1σ black/grey; " if bg is not None else "") + \
            "zoom window shaded grey"
        fig2.suptitle(head + f"\n{note}", fontsize=13)
        out["fig_time"] = fig2

    if not quiet:
        print(f"\n[ft_v0] RBW {rbw/1e3:.3g} kHz, band {band_mhz[0]:g}–"
              f"{band_mhz[1]:g} MHz, in-band power in {unit}")
        if bg is not None:
            print(f"  {bg['label']:34s} mean {bg['level']:9.4g} ± {bg['sd']:.3g}")
        for e in evs:
            print(f"  {e['label']:34s} mean {np.nanmean(e['p']):9.4g}   "
                  f"max {np.nanmax(e['p']):9.4g}   zoom {e['zoom_t'][0]:.4g}–"
                  f"{e['zoom_t'][1]:.4g} {time_unit}")

    if save:
        d_out = os.path.expanduser(str(save))
        os.makedirs(d_out, exist_ok=True)
        for fig, name in ((out["fig_freq"], f"ft_v0_freq_{tag}.png"),
                          (out["fig_time"], f"ft_v0_time_{tag}.png")):
            path = os.path.join(d_out, name)
            fig.savefig(path, dpi=dpi)
            out["saved"].append(path)
            if not quiet:
                print(f"saved {path}")
    return out


# --------------------------------------------------------------------------- #
#  ft_v1: ft_v0 + the spectrum of a chosen time window (third figure)
# --------------------------------------------------------------------------- #
FFT_WIN_COLOR = "#e6b800"   # the time window the windowed spectrum is taken over
TRIGGER_COLOR = "#c0392b"   # the capture trigger in a record with a pre-trigger part


def _ft_v1_zoom_window(t, y, zoom_t, zoom_width, zoom_peak="mean"):
    """``(t0, t1, peak)`` of the time-domain zoom, in the trace's time unit.

    ``zoom_t=(t0, t1)`` is taken as given (peak None). Otherwise the window is
    exactly ``peak - zoom_width/2 .. peak + zoom_width/2`` (clipped at the
    record's ends, never shifted), with ``peak`` the time of
    ``zoom_peak="mean"``: the highest ``zoom_width``-long running mean of the
    trace (robust against single noise spikes), or ``"max"``: the single
    highest point of the decimated trace."""
    if zoom_t is not None:
        return float(zoom_t[0]), float(zoom_t[1]), None
    tmin, tmax = float(np.nanmin(t)), float(np.nanmax(t))
    if not np.any(np.isfinite(y)):
        return tmin, min(tmax, tmin + zoom_width), None
    yy = np.nan_to_num(y, nan=float(np.nanmin(y)))
    if zoom_peak == "max":
        tc = float(t[int(np.argmax(yy))])
    elif zoom_peak == "mean":
        dt = float(np.nanmedian(np.diff(t))) if len(t) > 1 else zoom_width
        nk = int(np.clip(round(zoom_width / dt), 1, len(y)))
        ys = np.convolve(yy, np.ones(nk) / nk, mode="same")
        # mode="same" pads with zeros: keep the peak away from the ends, where
        # the running mean is biased low
        h = nk // 2
        lo_i, hi_i = (h, len(ys) - h) if len(ys) > 2 * h + 1 else (0, len(ys))
        tc = float(t[lo_i + int(np.argmax(ys[lo_i:hi_i]))])
    else:
        raise ValueError(f"zoom_peak {zoom_peak!r}: use 'mean' or 'max'")
    return max(tmin, tc - zoom_width / 2), min(tmax, tc + zoom_width / 2), tc


# per-event results of ft_v1 kept in memory (``memo=True``): a re-plot with other per-event
# settings (e.g. one event's spectrum window) recomputes only what changed
from collections import OrderedDict as _OrderedDict
_FT_MEMO = _OrderedDict()
FT_MEMO_MAX = 600           # entries (~1-2 MB each at RBW 10 kHz)


def ft_memo_clear():
    """drop every per-event result ft_v1 kept with ``memo=True``"""
    _FT_MEMO.clear()


def _ft_memo(use, key, fn):
    if not use:
        return fn()
    k = repr(key)
    if k in _FT_MEMO:
        _FT_MEMO.move_to_end(k)
        return _FT_MEMO[k]
    v = fn()
    _FT_MEMO[k] = v
    while len(_FT_MEMO) > FT_MEMO_MAX:
        _FT_MEMO.popitem(last=False)
    return v


def run_kind_line(kinds):
    """one title line saying which runs are BACKGROUND (tip held at the trap OFF level, no electrons
    expected) and which are trap runs, with the applied tip levels; ``kinds`` = {rid: C.run_kind}."""
    def _v(x):
        return "?" if x is None else f"{x:g}"

    def _rids(ks):
        return ", ".join(str(r) for r in ks)
    bg = {r: k for r, k in kinds.items() if k["background"]}
    tr = {r: k for r, k in kinds.items() if not k["background"]}
    parts = []
    if bg:
        k = next(iter(bg.values()))
        same = all((x["tip_on_V"], x["tip_off_V"]) == (k["tip_on_V"], k["tip_off_V"]) for x in bg.values())
        parts.append(f"BACKGROUND run{'s' if len(bg) > 1 else ''} RID {_rids(bg)}: tip held "
                     + (f"{_v(k['tip_on_V'])} V (TTL -> {_v(k['tip_off_V'])} V), trap ON "
                        f"{_v(k['tip_trap_on_V'])} V not applied" if same else "at the trap OFF level")
                     + ", no electrons expected")
    if tr:
        k = next(iter(tr.values()))
        same = all((x["tip_on_V"], x["tip_off_V"]) == (k["tip_on_V"], k["tip_off_V"]) for x in tr.values())
        parts.append(f"trap run{'s' if len(tr) > 1 else ''} RID {_rids(tr)}"
                     + (f": tip {_v(k['tip_on_V'])} -> {_v(k['tip_off_V'])} V" if same else ""))
    return " · ".join(parts)


def ft_v1(rid, band_mhz=FT_V0_BAND_MHZ, events=None, noise=None, lo_mhz=None,
          sideband=-1, rbw_khz=10.0, window="hann", tlim=None, time_unit="ms",
          decimation=3000, zoom_t=None, zoom_width=2.0, zoom_peak="mean",
          zoom_decimation=100, zoom_span_mhz=None, fft_t="zoom",
          power_unit="nW", db=False, show_drive=True, drive_mhz=None,
          drive_kw=None, label_scan=True, big_font=True, lw=1.0, save=None,
          prefix=None, dpi=150, quiet=False, noise_events=None, noise_t=None,
          show_trigger=True, fft_t_events=None, memo=False, mark_bg=False):
    """**ft_v1 — ft_v0 plus the spectrum of a chosen time window.**

    ``mark_bg=True`` (ft_v2's default) tags every event of a BACKGROUND run (``is_background``:
    tip held at the trap OFF level, no electrons expected; :func:`sa_rfsoc_corr.run_kind`) as
    "RID n BACKGROUND" in all labels and adds a run-kind line (background / trap, applied tip
    levels) to the figure titles; ``out["run_kind"]`` = {rid: run_kind dict}.

    Everything of :func:`ft_v0` (same arguments, same figures 1 and 2), with:

    * the time-domain zoom (panel 4) is ``zoom_t=(t0, t1)`` if given, else
      exactly ``peak ± zoom_width/2`` (clipped at the record's ends, not
      shifted), ``peak`` from ``zoom_peak="mean"`` (highest running mean over
      zoom_width, default) or ``"max"`` (highest point of the full trace);
    * Figure 3 (windowed spectrum): (5) the full spectrum and (6) the zoomed
      in-band spectrum of ONLY the samples in ``fft_t``: ``"zoom"`` (default)
      = each event's own zoom window, ``(t0, t1)`` = one window for every
      event, ``None`` = no figure 3. Same RBW request as the record spectrum
      (coarsened, with a note, if the window is too short to reach it);
    * that window is shaded in ``FFT_WIN_COLOR`` (amber) on the time panels.
    * ``fft_t_events``: a different spectrum window for some events, as
      ``{event: window}`` or ``{(rid, event): window}`` (the ``(rid, event)``
      entry wins), window = ``(t0, t1)``, ``"zoom"`` or ``None`` (no window
      for that event); every other event uses ``fft_t``. Default None.
    * ``memo=True`` keeps each event's pieces (record spectrum, power trace +
      zoom, window spectrum, drive spans, background) in memory
      (:data:`_FT_MEMO`, :func:`ft_memo_clear`), so a re-plot that changes
      only some of them is fast (the ft browser uses it). Same figures.

    ``rid`` can also be a list of ``(rid, [events])`` to overlay events of
    different runs. The background reference (all optional, the defaults give
    the old ft_v1 result): ``noise`` = an RID, a list of RIDs or of
    ``(rid, [events])``, or ``"self"`` (the analysed captures themselves);
    ``noise_events`` = which captures of it (default all usable ones);
    ``noise_t=(t0, t1)`` = only that part of each noise capture, in
    ``time_unit`` (default ``tlim``), e.g. ``noise="self", noise_t=(0, 9)``
    for the pre-trigger part of a DDR4-ring record. The same reference can be
    passed to every run, so runs compare against one noise floor.

    ``show_trigger``: a dashed red line at the capture trigger
    (:func:`trigger_time_s`; the drive sequence starts there) wherever the
    record has a pre-trigger part (DDR4 ring, e.g. 10 ms for RIDs
    12405-12435); records that start at the trigger get no line.

    ``save=<dir>`` writes ``ft_v1_freq_<tag>.png``, ``ft_v1_time_<tag>.png``
    and ``ft_v1_win_<tag>.png``. Returns ft_v0's dict plus ``"fig_win"`` and
    ``"axes_time"`` (the time panels, one row ``(full, zoom)`` per event); each
    event also carries ``peak_t``, ``fft_t``, ``f_win``, ``p_win_dbm``,
    ``rbw_win`` (``None`` where the window could not be transformed)."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import plot_ax

    wins = _norm_windows(tlim)
    if wins is not None and len(wins) > 1:
        raise ValueError("ft_v1 takes one tlim window (t0, t1)")
    if isinstance(fft_t, str) and fft_t != "zoom":
        raise ValueError("fft_t: 'zoom', (t0, t1) or None")
    if noise_t is not None:
        noise_t = (float(noise_t[0]), float(noise_t[1]))
        if not noise_t[1] > noise_t[0]:
            raise ValueError(f"noise_t {noise_t}: need t0 < t1")
    def _check_win(w, what):
        if w is None or (isinstance(w, str) and w == "zoom"):
            return w
        if isinstance(w, str):
            raise ValueError(f"{what}: 'zoom', (t0, t1) or None")
        w = (float(w[0]), float(w[1]))
        if not w[1] > w[0]:
            raise ValueError(f"{what} {w}: need t0 < t1")
        return w
    fft_t = _check_win(fft_t, "fft_t")
    fft_t_events = {(tuple(int(x) for x in k) if isinstance(k, (tuple, list))
                     else int(k)): _check_win(v, f"fft_t_events[{k!r}]")
                    for k, v in (fft_t_events or {}).items()}
    band_hz = (float(band_mhz[0]) * 1e6, float(band_mhz[1]) * 1e6)
    bw = band_hz[1] - band_hz[0]
    zs_mhz = (bw * 1.4 / 1e6) if zoom_span_mhz is None else float(zoom_span_mhz)
    fc_mhz = (band_hz[0] + band_hz[1]) / 2e6
    k_w = _w_to(power_unit)
    unit = "dBm" if db else power_unit
    to_s = C._unit_scale(time_unit, "s")
    dbm0 = float(counts2_to_dbm(1.0))

    def _pw(counts2):
        w = counts2_to_w(counts2)
        if db:
            with np.errstate(divide="ignore", invalid="ignore"):
                return 10 * np.log10(np.where(w > 0, w, np.nan) / 1e-3)
        return w * k_w

    def _band_power(run, m, lo, tl=tlim):
        z, fs, t0 = load_iq(run, m, tlim=tl, time_unit=time_unit)
        y = band_filter(z, fs, band_hz, lo=lo, sideband=sideband,
                        overwrite=True)
        del z
        p = y.real.astype(np.float32) ** 2 + y.imag.astype(np.float32) ** 2
        return p, fs, t0

    def _dbm(p):
        return 10 * np.log10(np.where(p > 0, p, np.nan)) + dbm0

    specs = [sp for sp in C._norm_run_specs(rid, events=events)]
    _resolve_events(specs, what="ft_v1")
    scan_line = _label_scans(specs, label_scan)
    kinds = {}
    for sp in specs:
        kinds[int(sp["rid"])] = C.run_kind(sp["run"])
        if mark_bg and kinds[int(sp["rid"])]["background"] and "BACKGROUND" not in sp["label"]:
            sp["label"] = f"{sp['label']} BACKGROUND"
    todo = [(sp, m) for sp in specs for m in sp["ev"]]
    if not todo:
        print("[ft_v1] nothing to analyse")
        return None
    colors = _sig_colors(len(todo))
    multi_rid = len({int(sp["rid"]) for sp in specs}) > 1
    evs, rbw, nseg = [], None, None
    for (sp, m), col in zip(todo, colors):
        run = sp["run"]
        lo = lo_hz(run, lo_mhz)
        n_ev = C._event_number(m["npz"])
        lab = f"{sp['label']} · event {n_ev}"
        if not quiet:
            print(f"[ft_v1] {lab}")
        ident = (int(sp["rid"]), str(m["npz"]))

        def _rec_spec():
            zs, fs, _ = load_iq_windows(run, m, tlim=tlim, time_unit=time_unit)
            sx = spectrum(zs, fs, lo=lo, rbw_hz=rbw_khz * 1e3, window=window,
                          sideband=sideband, quiet=bool(evs))
            del zs
            return {k: sx[k] for k in ("f", "p", "rbw", "nseg")}
        sx = _ft_memo(memo, ("spec", ident, tlim, time_unit, rbw_khz, window,
                             sideband, lo), _rec_spec)
        rbw, nseg = sx["rbw"], sx["nseg"]

        def _trace():
            p, fs, t0 = _band_power(run, m, lo)
            t, _, _, mean = _envelope_fs(p, fs, t0, step=int(decimation))
            t = t / to_s
            z0, z1, peak = _ft_v1_zoom_window(t, _pw(mean), zoom_t, zoom_width,
                                              zoom_peak)
            zt = (z0, z1)
            i0 = max(0, int((zt[0] * to_s - t0) * fs))
            i1 = min(len(p), int(np.ceil((zt[1] * to_s - t0) * fs)))
            tz, _, _, mz = _envelope_fs(p[i0:i1], fs, t0 + i0 / fs,
                                        step=int(zoom_decimation))
            del p
            return {"t": t, "mean": mean, "zt": zt, "peak": peak, "tz": tz,
                    "mz": mz}
        tr = _ft_memo(memo, ("trace", ident, band_hz, lo, sideband, tlim,
                             time_unit, int(decimation), zoom_t, zoom_width,
                             zoom_peak, int(zoom_decimation), bool(db)), _trace)
        t, y, zt, peak = tr["t"], _pw(tr["mean"]), tr["zt"], tr["peak"]
        tz, mz = tr["tz"], tr["mz"]
        # windowed spectrum: only the samples inside fft window
        ft = fft_t
        for k in ((int(sp["rid"]), n_ev), n_ev):
            if k in fft_t_events:
                ft = fft_t_events[k]
                break
        ft = None if ft is None else (zt if ft == "zoom" else ft)
        fw = pw = rbw_w = None
        if ft is not None:
            def _win_spec():
                try:
                    zw, fs_w, _ = load_iq_windows(run, m, tlim=ft,
                                                  time_unit=time_unit)
                    sw = spectrum(zw, fs_w, lo=lo, rbw_hz=rbw_khz * 1e3,
                                  window=window, sideband=sideband, quiet=quiet)
                    del zw
                    return {"f": sw["f"], "p": sw["p"], "rbw": sw["rbw"]}
                except ValueError as e:
                    return {"err": str(e)}
            sw = _ft_memo(memo, ("win", ident, tuple(ft), time_unit, rbw_khz,
                                 window, sideband, lo), _win_spec)
            if "err" in sw:
                print(f"[ft_v1] {lab}: no windowed spectrum for {ft}: {sw['err']}")
            else:
                fw, pw, rbw_w = sw["f"], _dbm(sw["p"]), sw["rbw"]
        drive = None
        if show_drive:
            mode = "programmed" if show_drive == "programmed" else "measured"
            kw = {"quiet": True, **(drive_kw or {})}
            drive = _ft_memo(
                memo, ("drive", ident, mode, drive_mhz, lo_mhz, sideband,
                       time_unit, sorted(kw.items())),
                lambda: _drive_spans(run, m, mode, f_drive_mhz=drive_mhz,
                                     lo=lo_mhz, sideband=sideband,
                                     time_unit=time_unit, kw=kw))
        t_trig = trigger_time_s(run, m) / to_s
        evs.append({"rid": sp["rid"], "event": n_ev, "label": lab,
                    "short": _short_label(sp["rid"], n_ev, multi_rid,
                                          kinds[int(sp["rid"])]["background"]),
                    "color": col, "f": sx["f"], "p_dbm": _dbm(sx["p"]),
                    "t": t, "p": y, "zoom_t": zt, "peak_t": peak,
                    "t_trig": t_trig if t_trig > 0 else None,
                    "tz": tz / to_s, "pz": _pw(mz), "drive_on": drive,
                    "fft_t": ft, "f_win": fw, "p_win_dbm": pw, "rbw_win": rbw_w})

    bg = None
    if isinstance(noise, str) and noise.strip().lower() == "self":
        noise = [(sp["rid"], [C._event_number(m["npz"]) for m in sp["ev"]]
                  if noise_events is None else noise_events) for sp in specs]
    if noise is not None:
        nt = tlim if noise_t is None else noise_t
        try:
            nspecs = _resolve_events(C._norm_run_specs(noise, events=noise_events),
                                     what="ft_v1 background")
            if not nspecs:
                raise ValueError("no usable background capture")
            nlist = [(sp["rid"], [C._event_number(m["npz"]) for m in sp["ev"]])
                     for sp in nspecs]
            b = _ft_memo(memo, ("bgspec", nlist, lo_mhz, rbw_khz, sideband,
                                window, nt, time_unit),
                         lambda: background_spectrum(
                             nlist, lo_mhz=lo_mhz, rbw_khz=rbw_khz,
                             sideband=sideband, window=window, tlim=nt,
                             time_unit=time_unit))
            levels = []
            for sp in nspecs:
                for m in sp["ev"]:
                    def _lev(sp=sp, m=m):
                        p, fs, t0 = _band_power(sp["run"], m,
                                                lo_hz(sp["run"], lo_mhz), tl=nt)
                        _, _, _, mb = _envelope_fs(p, fs, t0, step=int(decimation))
                        del p
                        return mb
                    mb = _ft_memo(memo, ("bglev", (int(sp["rid"]), str(m["npz"])),
                                         band_hz, lo_mhz, sideband, nt,
                                         time_unit, int(decimation)), _lev)
                    levels.append(_pw(mb))
            lv = np.concatenate(levels)
            if noise_events is None and noise_t is None and not isinstance(noise, list):
                what = f"RID {noise}"                      # the old ft_v1 label
            else:
                what = "; ".join(f"RID {r} ev {','.join(map(str, e))}" for r, e in nlist)
                if nt is not None:
                    what += f" · {nt[0]:g}–{nt[1]:g} {time_unit}"
            bg = {"f": b["f"], "p_dbm": 10 * np.log10(b["p"]) + dbm0,
                  "n": b["n"], "level": float(np.nanmean(lv)),
                  "sd": float(np.nanstd(lv)), "events": nlist, "t": nt,
                  "label": f"{what} · mean of {b['n']} (background)"}
        except (ValueError, FileNotFoundError) as e:
            print(f"[ft_v1] background {noise}: {e}")

    tag = prefix or _tag(rid)
    kind_line = run_kind_line(kinds) if mark_bg else None
    n_ev_tot = len(evs)
    show_legend = n_ev_tot > 1 or bg is not None
    # caption sentences shared by every figure (settings, which captures, run kind)
    ev_desc = ("Event: " if n_ev_tot == 1 else "Events: ") + "; ".join(e["label"] for e in evs)
    common = [f"Band {band_mhz[0]:g}–{band_mhz[1]:g} MHz, RBW {rbw/1e3:.3g} kHz, {nseg} averages"
              + (f", t = {_tlim_label(tlim, time_unit)}" if tlim else ""),
              ev_desc,
              (f"Dashed: background, {bg['label']}" if bg is not None else None),
              scan_line or None, kind_line or None]
    out = {"fig_freq": None, "fig_time": None, "fig_win": None, "events": evs,
           "background": bg, "rbw": rbw, "unit": unit, "saved": [], "run_kind": kinds}

    def _spec_pair(a1, a2, key_f, key_p, title_full, title_zoom):
        for ax, full in ((a1, True), (a2, False)):
            if bg is not None:
                f, p = bg["f"], bg["p_dbm"]
                if not full:
                    f, p = _crop(f, p, fc_mhz * 1e6, zs_mhz * 1e6)
                plot_ax(ax, f / 1e6, p, "--", color=NOISE_COLOR, lw=1.5,
                        zorder=1, label="background" if full else None)
            for e in evs:
                if e[key_f] is None:
                    continue
                f, p = e[key_f], e[key_p]
                if not full:
                    f, p = _crop(f, p, fc_mhz * 1e6, zs_mhz * 1e6)
                plot_ax(ax, f / 1e6, p, color=e["color"], lw=lw, zorder=2,
                        label=e["short"] if full else None)
            ax.axvspan(*band_mhz, color="0.85", zorder=0)
            ax.set_xlabel("RF frequency (MHz)")
            ax.set_ylabel("power per RBW bin (dBm)")
            if full:
                f = next((e[key_f] for e in evs if e[key_f] is not None), None)
                if f is not None:
                    ax.set_xlim(f[0] / 1e6, f[-1] / 1e6)
                ax.set_title(title_full)
                if show_legend:
                    ax.legend(fontsize=11, loc="upper right", ncol=1 + len(evs) // 6)
            else:
                ax.set_xlim(fc_mhz - zs_mhz / 2, fc_mhz + zs_mhz / 2)
                ax.set_title(title_zoom)

    with C._rc(big_font=big_font):
        # ---- figure 1: whole-record spectrum ---------------------------------
        fig1, (a1, a2) = plt.subplots(
            1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2, 1]},
            layout="constrained")
        _spec_pair(a1, a2, "f", "p_dbm", "(a) full spectrum", "(b) in-band")
        fig1.suptitle(f"RID {tag}: spectrum", fontsize=15)
        fig_caption(fig1, 1, "Power spectrum of the whole record",
                    [f"(a) Full spectrum and (b) zoom on the analysis band (grey, "
                     f"{band_mhz[0]:g}–{band_mhz[1]:g} MHz), power per RBW bin on the ADC scale",
                     *common, "Analysis ft_v1"])
        out["fig_freq"] = fig1

        # ---- figure 2: in-band power vs time --------------------------------
        n = len(evs)
        fig2, axs = plt.subplots(
            n, 2, figsize=(16, max(4.0, 2.4 * n + 1.2)), squeeze=False,
            gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
        for (af, az), e in zip(axs, evs):
            for ax, t, y, zoom in ((af, e["t"], e["p"], False),
                                   (az, e["tz"], e["pz"], True)):
                if e["drive_on"]:
                    for u, v in e["drive_on"]:
                        ax.axvspan(u, v, color=DRIVE_COLOR, alpha=0.12, lw=0,
                                   zorder=0)
                if bg is not None:
                    ax.axhspan(bg["level"] - bg["sd"], bg["level"] + bg["sd"],
                               color=NOISE_BAND_COLOR, alpha=0.3, lw=0, zorder=1)
                    ax.axhline(bg["level"], color=NOISE_COLOR, ls="--", lw=1.5,
                               zorder=1)
                if e["fft_t"] is not None:
                    ax.axvspan(*e["fft_t"], color=FFT_WIN_COLOR, alpha=0.35,
                               lw=0, zorder=0.5)
                    for x in e["fft_t"]:
                        ax.axvline(x, color=FFT_WIN_COLOR, lw=1.5, zorder=3)
                if show_trigger and e["t_trig"] is not None:
                    ax.axvline(e["t_trig"], color=TRIGGER_COLOR, ls="--", lw=1.5,
                               zorder=3)
                plot_ax(ax, t, y, color=e["color"], lw=lw, zorder=2)
                if zoom:
                    ax.set_xlim(e["zoom_t"])
                else:
                    ax.axvspan(*e["zoom_t"], color="0.6", alpha=0.35, lw=0,
                               zorder=0.4)
                    if (bg is not None and bg["t"] is not None and
                            any(r == e["rid"] and e["event"] in ev
                                for r, ev in bg["events"])):
                        # this capture is (part of) the noise reference: mark the window
                        ax.axvspan(*bg["t"], ymin=0, ymax=0.06, color=NOISE_COLOR,
                                   alpha=0.5, lw=0, zorder=3)
                    if e["peak_t"] is not None:
                        ax.axvline(e["peak_t"], color="0.3", ls=":", lw=1.2,
                                   zorder=3)
                    ax.set_xlim(np.nanmin(t), np.nanmax(t))
                    if n > 1:           # which event this row is: a short corner tag
                        ax.text(0.01, 0.95, e["short"], transform=ax.transAxes,
                                ha="left", va="top", color=e["color"], fontsize=12,
                                bbox=dict(fc="w", ec="none", alpha=0.7))
                ax.set_ylabel(f"P ({unit})")
        axs[0, 0].set_title("(a) full record")
        axs[0, 1].set_title("(b) zoom")
        axs[-1, 0].set_xlabel(f"time in capture ({time_unit})")
        axs[-1, 1].set_xlabel(f"time in capture ({time_unit})")
        zdesc = ("the zoom window (grey in a) is the given one" if zoom_t is not None else
                 f"the zoom window (grey in a) is the peak ± {zoom_width / 2:g} {time_unit}, "
                 f"peak = highest {'running mean' if zoom_peak == 'mean' else 'point'} "
                 f"(dotted line)")
        trig = [e["t_trig"] for e in evs if e["t_trig"] is not None]
        keys = [("green shading: drive on" if any(e.get("drive_on") for e in evs) else None),
                ("dashed line and band: background mean ± 1σ" if bg is not None else None),
                (f"red dashed line: capture trigger ({trig[0]:.4g} {time_unit})"
                 if show_trigger and trig else None),
                ("amber: window of the window-spectrum figure"
                 if any(e["fft_t"] is not None for e in evs) else None)]
        fig2.suptitle(f"RID {tag}: in-band power", fontsize=15)
        fig_caption(fig2, 2, "In-band power vs time",
                    [f"(a) Full record, mean of {decimation} samples per point; (b) zoom, "
                     f"{zoom_decimation} samples per point; {zdesc}",
                     "; ".join(k for k in keys if k), *common, "Analysis ft_v1"])
        out["fig_time"] = fig2
        out["axes_time"] = axs        # rows = events: (full record, zoom)

        # ---- figure 3: spectrum of the chosen time window --------------------
        if any(e["f_win"] is not None for e in evs):
            fig3, (b1, b2) = plt.subplots(
                1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2, 1]},
                layout="constrained")
            _spec_pair(b1, b2, "f_win", "p_win_dbm", "(a) full spectrum, window only",
                       "(b) in-band, window only")
            rw = sorted({round(e["rbw_win"] / 1e3, 3) for e in evs
                         if e["rbw_win"] is not None})
            wdesc = ("per-event windows" if fft_t_events else
                     "each event's zoom window" if fft_t == "zoom" else
                     f"{fft_t[0]:g}–{fft_t[1]:g} {time_unit}")
            wins_txt = "; ".join(f"{e['short']} {e['fft_t'][0]:.4g}–{e['fft_t'][1]:.4g} {time_unit}"
                                 for e in evs if e["fft_t"] is not None)
            fig3.suptitle(f"RID {tag}: spectrum of the time window", fontsize=15)
            fig_caption(fig3, 3, "Spectrum of the samples in one time window only",
                        [f"(a) Full spectrum and (b) zoom on the band (grey) of {wdesc} "
                         f"(amber in the in-band power figure): {wins_txt}",
                         f"RBW {', '.join(f'{x:g}' for x in rw)} kHz",
                         *common[1:], "Analysis ft_v1"])
            out["fig_win"] = fig3

    if not quiet:
        print(f"\n[ft_v1] RBW {rbw/1e3:.3g} kHz, band {band_mhz[0]:g}–"
              f"{band_mhz[1]:g} MHz, in-band power in {unit}")
        if bg is not None:
            print(f"  {bg['label']:34s} mean {bg['level']:9.4g} ± {bg['sd']:.3g}")
        for e in evs:
            print(f"  {e['label']:34s} mean {np.nanmean(e['p']):9.4g}   "
                  f"max {np.nanmax(e['p']):9.4g}   zoom {e['zoom_t'][0]:.4g}–"
                  f"{e['zoom_t'][1]:.4g} {time_unit}"
                  + (f"   peak {e['peak_t']:.4g}" if e["peak_t"] is not None else ""))

    if save:
        d_out = os.path.expanduser(str(save))
        os.makedirs(d_out, exist_ok=True)
        for fig, name in ((out["fig_freq"], f"ft_v1_freq_{tag}.png"),
                          (out["fig_time"], f"ft_v1_time_{tag}.png"),
                          (out["fig_win"], f"ft_v1_win_{tag}.png")):
            if fig is None:
                continue
            path = os.path.join(d_out, name)
            fig.savefig(path, dpi=dpi)
            out["saved"].append(path)
            if not quiet:
                print(f"saved {path}")
    return out


# --------------------------------------------------------------------------- #
#  ft_v2: ft_v1 + out-of-band excitation and a real-signal test
# --------------------------------------------------------------------------- #
FT_V2_SNR_MIN = 1.3      # in-band power in the detection window / baseline, at least
FT_V2_OOB_TOL = 0.05     # |out-of-band power in the detection window / baseline - 1|, at most
DET_COLOR = "C3"         # detection window (fig. 4)
BASE_COLOR = "0.55"      # baseline window (fig. 4)
OOB_COLOR = "C1"         # out-of-band power (fig. 4)
AWG_COLOR = "k"          # AWG trap-RF attenuator curve (fig. 2, right axis; events use C0..)
BG_TRACE_COLOR = "C7"    # averaged background-run trace (figs. 2 and 4)


def inout_band_trace(z, fs, lo, band_hz, sideband=-1, nseg=3000, guard_hz=5e6,
                     edge_frac=0.9, t0=0.0, chunk=4000):
    """In-band AND out-of-band power vs time of one complex record, from ONE short-time FFT.

    The record is cut into blocks of ``nseg`` samples (no overlap); each block's Hann-windowed
    periodogram is scaled so that it sums to the block's mean ``|z|²`` (counts², the scale of
    :func:`counts2_to_w`) and summed over

    * in-band: the RF band ``band_hz`` (Hz);
    * out-of-band: every bin OUTSIDE ``band ± guard_hz`` and inside ``edge_frac`` of the
      Nyquist band (|f_baseband| < edge_frac·fs/2: the DDC filter roll-off at the edges is left
      out). Nothing else is removed, so it is the TOTAL out-of-band power the ADC sees: the
      drive tone, spurs and broadband pick-up all count.

    Returns ``{"t": block centres [s], "p_in", "p_oob": [counts²] per block, "f_res": bin width
    [Hz], "bw_oob": out-of-band bandwidth summed [Hz], "bw_in"}``."""
    from scipy import fft as sfft
    nseg = int(nseg)
    nb = len(z) // nseg
    if nb < 1:
        raise ValueError(f"record of {len(z)} samples is shorter than one block ({nseg})")
    w = np.hanning(nseg).astype(np.float32)
    norm = float(nseg * np.sum(w.astype(np.float64) ** 2))
    fbb = sfft.fftfreq(nseg, 1.0 / fs)
    s = 1.0 if sideband > 0 else -1.0
    frf = lo + s * fbb
    lo_b, hi_b = float(min(band_hz)), float(max(band_hz))
    m_in = (frf >= lo_b) & (frf <= hi_b)
    m_oob = (~((frf >= lo_b - guard_hz) & (frf <= hi_b + guard_hz))
             & (np.abs(fbb) < edge_frac * fs / 2))
    if not m_in.any():
        raise ValueError(f"band {lo_b/1e6:g}-{hi_b/1e6:g} MHz is outside the record")
    p_in = np.empty(nb, np.float64)
    p_oob = np.empty(nb, np.float64)
    for i in range(0, nb, chunk):
        j = min(nb, i + chunk)
        blk = np.asarray(z[i * nseg:j * nseg]).reshape(j - i, nseg) * w
        X = sfft.fft(blk, axis=1, workers=-1)
        del blk
        P = (X.real.astype(np.float32) ** 2 + X.imag.astype(np.float32) ** 2)
        del X
        p_in[i:j] = P[:, m_in].sum(1, dtype=np.float64) / norm
        p_oob[i:j] = P[:, m_oob].sum(1, dtype=np.float64) / norm
        del P
    t = t0 + (np.arange(nb) + 0.5) * nseg / fs
    df = fs / nseg
    return {"t": t, "p_in": p_in, "p_oob": p_oob, "f_res": df,
            "bw_in": float(m_in.sum() * df), "bw_oob": float(m_oob.sum() * df)}


def _persist_s(run):
    """length of the trigger condition [s]: ``rfsoc_persist_us`` for a persistence trigger,
    else 1 ms"""
    a = run.get("args") or {}
    if str(a.get("rfsoc_trigger_mode", "")).lower() == "persist" and a.get("rfsoc_persist_us"):
        return float(a["rfsoc_persist_us"]) * 1e-6
    return 1e-3


def awg_wave(run):
    """The AWG -> ZX73 trap-RF attenuator scan of a ``FeedbackWithRFSoCTTLAWG(Persist)`` run, or
    None for runs without one.

    The tip-off TTL of every event also triggers the Rigol AWG, which plays the stored waveform
    (datasets ``awg_wave_t_s`` from the TTL edge, ``awg_wave_V`` = ZX73 Vctrl; holds ``V_hold``
    before and after). Returns ``{"t_s", "V", "rel_p", "V_hold", "V_dip", "t_delay", "dip_db",
    "profile"}``: ``rel_p`` = trap-RF power after the attenuator relative to V_hold (linear, from
    the in-situ ZX73 calibration of 2026-10-23, :func:`var_attn_utils.zx73_rel_db_measured`)."""
    import h5py
    from edes.modules.variable_attenuator import var_attn_utils as VA
    a = run.get("args") or {}
    h5 = run.get("h5")
    t = v = rel_stored = None
    if h5 and os.path.exists(h5):
        try:
            with h5py.File(h5, "r") as f:
                ds = f.get("datasets")
                if ds is not None and "awg_wave_t_s" in ds and "awg_wave_V" in ds:
                    t = np.asarray(ds["awg_wave_t_s"][()], float)
                    v = np.asarray(ds["awg_wave_V"][()], float)
                    if "awg_wave_rel_db" in ds:      # forced-window runs (2026-11-25): the run's own VA calibration
                        rel_stored = np.asarray(ds["awg_wave_rel_db"][()], float)
        except OSError:
            pass
    if t is None:
        if a.get("V_hold") is None or a.get("V_dip") is None or not (
                "AWG" in os.path.basename(str(h5 or "")) or a.get("tip_off_mode") is not None):
            return None
        # not stored (run still going, or stopped before run()): rebuild it from the args as
        # RigolAWGTriggeredDip.waveform does (linear_dB: linear in datasheet dB)
        td, dn, dw, up = (float(a.get(k) or 0.0) for k in ("t_delay", "t_down", "t_dwell", "t_up"))
        vh, vd = float(a["V_hold"]), float(a["V_dip"])
        per = dn + dw + up
        tt = np.linspace(0.0, per, 2000)
        x = np.interp(tt, [0, dn, dn + dw, per], [0, 1, 1, 0])
        if str(a.get("profile")) == "linear_dB":
            a0, a1 = VA.zx73_attn_db(vh), VA.zx73_attn_db(vd)
            vv = np.asarray(VA.zx73_vctrl(a0 + (a1 - a0) * x), float)
        else:
            vv = vh + (vd - vh) * x
        vv[0] = vv[-1] = vh
        t = np.concatenate([[0.0], tt + td]) if td > 0 else tt
        v = np.concatenate([[vh], vv]) if td > 0 else vv
    vh = float(a.get("V_hold", v[0]))
    if rel_stored is not None and rel_stored.shape == v.shape:
        rel_db = rel_stored                  # dB rel. P_load from the run's in-situ table (va_calibration arg)
    else:
        rel_db = VA.zx73_rel_db_measured(v) - VA.zx73_rel_db_measured(vh)
    return {"t_s": t, "V": v, "rel_p": 10 ** (rel_db / 10), "V_hold": vh,
            "V_dip": float(a.get("V_dip", v.min())), "t_delay": float(a.get("t_delay", 0.0)),
            "dip_db": float(rel_db.min()), "profile": a.get("profile")}


def _ft_v2_windows(det_t, base_t, t_trig_s, persist_s, zoom_t_s, t_rec_s):
    """(det, base, note) in s. det: "trigger" = the trigger condition [t_trig - persist, t_trig]
    (records that start at the trigger have none: their time zoom instead), "zoom" = ft_v1's
    time zoom, or (t0, t1). base None = the pre-trigger part, 5 ms clear of the trigger
    (from max(record start + 1 ms, trigger - 45 ms)), or the last 30 % of the record when there
    is no such part; else (t0, t1)."""
    t_a, t_b = t_rec_s
    note = []
    if isinstance(det_t, str) and det_t == "trigger":
        if t_trig_s and t_trig_s > 0:
            det = (t_trig_s - persist_s, t_trig_s)
        else:
            det = tuple(zoom_t_s)
            note.append("no pre-trigger: detection window = time zoom")
    elif isinstance(det_t, str) and det_t == "zoom":
        det = tuple(zoom_t_s)
    else:
        det = (float(det_t[0]), float(det_t[1]))
    if base_t is None:
        if t_trig_s and t_trig_s - 5e-3 - (t_a + 1e-3) >= 1e-3:
            base = (max(t_a + 1e-3, t_trig_s - 45e-3), t_trig_s - 5e-3)
        else:
            base = (t_a + 0.7 * (t_b - t_a), t_b)
            note.append("baseline = last 30 % of the record")
    else:
        base = (float(base_t[0]), float(base_t[1]))
    return det, base, "; ".join(note)


def signal_test(tr, det, base, snr_min=FT_V2_SNR_MIN, oob_tol=FT_V2_OOB_TOL):
    """the real-signal test on an :func:`inout_band_trace` result: mean in-band and out-of-band
    power in the detection window ``det`` and the baseline window ``base`` (s).

    * ``snr`` = P_in(det) / P_in(base)
    * ``oob_ratio`` = P_oob(det) / P_oob(base): the out-of-band excitation at detection
    * ``leak`` = ΔP_oob / ΔP_in: how much of the extra power is out of band (≈ 0 for a signal
      that is in the band only; ≳ 1 for broadband pick-up)

    verdict: ``"signal"`` (snr >= snr_min and |oob_ratio - 1| <= oob_tol), ``"broadband"``
    (snr passes, out-of-band power changed too), ``"below SNR"`` or ``"no data"`` (a window
    without recorded data: blocks that are all zero = a ring-buffer gap are left out). Powers in
    counts² (``*_c2``)."""
    t = tr["t"]
    ok = (tr["p_in"] + tr["p_oob"]) > 0          # zero-filled ring-buffer gaps carry no data
    md = (t >= det[0]) & (t <= det[1]) & ok
    mb = (t >= base[0]) & (t <= base[1]) & ok
    r = {"det": [float(det[0]), float(det[1])], "base": [float(base[0]), float(base[1])],
         "n_det": int(md.sum()), "n_base": int(mb.sum()), "snr_min": float(snr_min),
         "oob_tol": float(oob_tol)}
    if md.sum() < 1 or mb.sum() < 2:
        r.update(verdict="no data", snr=None, oob_ratio=None, leak=None)
        return r
    pin_b, pin_d = float(tr["p_in"][mb].mean()), float(tr["p_in"][md].mean())
    po_b, po_d = float(tr["p_oob"][mb].mean()), float(tr["p_oob"][md].mean())
    snr = pin_d / pin_b if pin_b > 0 else None
    oob = po_d / po_b if po_b > 0 else None
    d_in, d_oob = pin_d - pin_b, po_d - po_b
    leak = d_oob / d_in if d_in > 0 else None
    # block-to-block scatter of the baseline, scaled to the detection window: how many sigma
    sd_o = float(tr["p_oob"][mb].std(ddof=1)) / np.sqrt(md.sum()) if mb.sum() > 2 else None
    ok_snr = snr is not None and snr >= snr_min
    ok_oob = oob is not None and abs(oob - 1) <= oob_tol
    verdict = ("signal" if ok_snr and ok_oob else "broadband" if ok_snr else "below SNR")
    r.update(pin_base_c2=pin_b, pin_det_c2=pin_d, poob_base_c2=po_b, poob_det_c2=po_d,
             snr=snr, oob_ratio=oob, leak=leak, verdict=verdict,
             oob_sigma=(d_oob / sd_o) if sd_o else None)
    return r


FT_V2_CAPTION_LINES = 3     # user 2026-11-24: every ft_v2 caption at most 3 lines


def _ft_v2_uniform(out):
    """all ft_v2 figures the SAME size (the spectrum figure's, 16 x 6.5 in, or the tallest one when
    several events make a figure taller) and headline-style titles / axis labels / legends
    (user 2026-11-24: "Time in Capture (ms)")"""
    from edes.utils.plotting import title_case_figure
    figs = [out.get(k) for k in ("fig_freq", "fig_time", "fig_win", "fig_oob")]
    figs = [f for f in figs if f is not None]
    if not figs:
        return
    w = max(f.get_figwidth() for f in figs)
    h = max(f.get_figheight() for f in figs)
    for f in figs:
        title_case_figure(f)
        f.set_size_inches(w, h)


def _ft_v2_captions(out, a, snr_min, oob_tol, rel_bin, mark_bg, max_lines=FT_V2_CAPTION_LINES):
    """Replace the (ft_v1 + ft_v2) captions of the four ft_v2 figures by concise ones, at most
    ``max_lines`` lines: what the panels show + the key result. Run settings, calibration details and
    the full run description stay in the log / printout. Parts are ordered by importance (fig_caption
    drops the trailing ones if a caption would still be too long)."""
    tu = a["time_unit"]
    band = f"{a['band_mhz'][0]:g}–{a['band_mhz'][1]:g} MHz"
    evs = out.get("events") or []
    shorts = [e["short"] for e in evs]
    ev_txt = (", ".join(shorts) if len(shorts) <= 4 else f"{len(shorts)} events")
    kinds = out.get("run_kind") or {}
    if mark_bg and kinds and all(k["background"] for k in kinds.values()):
        run_txt = f"{ev_txt.capitalize()}, background run (no electrons expected)"
    elif mark_bg and kinds and any(k["background"] for k in kinds.values()):
        run_txt = f"{ev_txt.capitalize()}, background and trap runs"
    else:
        run_txt = ev_txt.capitalize()
    rbw = out.get("rbw")
    bg = out.get("background") is not None
    # only when spans were drawn (show_drive="programmed" and no drive programmed -> no green, no key; 2026-11-25)
    keys_time = [("green: drive on" if any(e.get("drive_on") for e in evs) else None),
                 ("red dashed: trigger" if any(e.get("t_trig") is not None for e in evs) else None),
                 ("amber: window of the window spectrum" if any(e.get("fft_t") is not None for e in evs)
                  else None),
                 ("black (right axis): trap-RF power relative to V_hold" if any(e.get("awg") for e in evs)
                  else None),
                 ("grey: background mean" if out.get("bg_trace") is not None else None)]
    keys_time = "; ".join(k for k in keys_time if k)
    zoom = ("the given window" if a.get("zoom_t") is not None
            else f"the peak ± {float(a['zoom_width']) / 2:g} {tu}")
    f_ = lambda x, p=3: "-" if x is None else f"{x:.{p}g}"
    oob = out.get("oob") or []
    res = "; ".join((f"{e['short']}: " if len(oob) > 1 else "")
                    + f"SNR {f_(r['snr'])}, verdict {r['verdict']}" for e, r in zip(evs, oob))
    caps = {
        "fig_freq": ("Power spectrum of the whole record", [
            f"(a) Full spectrum, (b) zoom on the band (grey, {band})"
            + (f", RBW {rbw / 1e3:.3g} kHz" if rbw else "") + ("; dashed: background" if bg else ""),
            run_txt]),
        "fig_time": ("In-band power vs time", [
            f"(a) Full record, (b) zoom on {zoom} (grey in a)", keys_time, run_txt]),
        "fig_win": ("Spectrum of one time window", [
            "(a) Full spectrum, (b) zoom on the band (grey), of the amber window of the in-band power "
            "figure only: " + "; ".join(f"{e['fft_t'][0]:.4g}–{e['fft_t'][1]:.4g} {tu}"
                                        for e in evs if e.get("fft_t") is not None), run_txt]),
        "fig_oob": ("Real-signal test", [
            f"(a) In-band ({band}) and (b) out-of-band power relative to the baseline (grey), "
            f"{rel_bin:g} {tu} bins; red: detection window",
            f"A signal needs SNR ≥ {snr_min:g} (dotted) and out-of-band power within ± "
            f"{100 * oob_tol:g} % (orange)", res, run_txt]),
    }
    for k, (lead, parts) in caps.items():
        fig = out.get(k)
        if fig is not None:
            num = (getattr(fig, "_ft_caption", None) or (None,))[0]
            fig_caption(fig, num, lead, parts, max_lines=max_lines)


def ft_v2(rid, det_t="trigger", base_t=None, snr_min=FT_V2_SNR_MIN, oob_tol=FT_V2_OOB_TOL,
          oob_guard_mhz=5.0, oob_edge_frac=0.9, rel_bin=0.1, awg=True, bg_trace=True, **kw):
    """**ft_v2 — ft_v1 plus the out-of-band excitation and a real-signal test.**

    Everything of :func:`ft_v1` (same keyword arguments, figures 1-3 unchanged), plus for every
    event, from one short-time FFT of the record (:func:`inout_band_trace`, blocks of
    ``decimation`` samples, Hann):

    * the in-band power P_in(t) (``band_mhz``) and the **out-of-band power** P_oob(t) = the total
      power outside ``band ± oob_guard_mhz`` within ``oob_edge_frac`` of the Nyquist band;
    * a **detection window** ``det_t``: ``"trigger"`` (default) = the trigger condition, the
      ``rfsoc_persist_us`` (1 ms) before the trigger, i.e. what the board saw when it decided
      "signal" (records that start at the trigger: the time zoom); ``"zoom"`` = ft_v1's time
      zoom; or ``(t0, t1)`` in ``time_unit``;
    * a **baseline window** ``base_t``: default the pre-trigger part, 5 ms clear of the trigger
      (from max(record start + 1 ms, trigger − 45 ms)); records without one: the last 30 %;
      or ``(t0, t1)``;
    * :func:`signal_test`: ``snr`` = P_in(det)/P_in(base), the **out-of-band excitation**
      ``oob_ratio`` = P_oob(det)/P_oob(base) (and ΔP_oob in ``power_unit``), ``leak`` =
      ΔP_oob/ΔP_in. A **real signal** = ``snr >= snr_min`` (1.3) AND ``|oob_ratio − 1| <=
      oob_tol`` (5 %): the in-band power rises, the rest of the spectrum does not.
      Verdict "signal" / "broadband" (in-band up but out-of-band changed too) / "below SNR".

    Figure 4 (``fig_oob``): per event, (7) P_in/P_in(base) and (8) P_oob/P_oob(base) over the
    record, averaged in ``rel_bin`` (``time_unit``) bins, baseline grey, detection window red,
    the SNR threshold and the out-of-band tolerance band drawn, verdict in the title.

    ``awg=True``: runs with an AWG-driven trap-RF attenuator (``FeedbackWithRFSoCTTLAWG``,
    ``...Persist``; :func:`awg_wave`) get the attenuator curve on every time panel of figure 2,
    black, right axis = trap-RF power / power at V_hold (linear, in-situ ZX73 calibration), at
    the trigger (= the tip-off TTL edge that starts the AWG) + the stored waveform time; outside
    the waveform the AWG holds V_hold. ``e["awg"]`` / ``out["oob"][i]["awg"]`` summarise it.

    ``bg_trace=True`` with ``noise=`` (background RID / list of RIDs / list of ``(rid, [events])``;
    ``noise_events`` restricts it): the background captures' in-band power vs time, each aligned at ITS
    trigger and averaged over all background captures, is overlaid in grey on every time panel of figure 2
    (power_unit) and, relative to its own baseline window, on both panels of figure 4. ``out["bg_trace"]``.

    ``save=<dir>`` writes ``ft_v2_{freq,time,win,oob}_<tag>.png``. Returns ft_v1's dict plus
    ``"fig_oob"`` and ``"oob"`` (one dict per event: rid, event, det/base windows, snr,
    oob_ratio, leak, verdict, the four mean powers in ``power_unit``, ``p_oob_base`` etc.);
    each event of ``out["events"]`` also carries its dict as ``e["oob"]``."""
    import contextlib
    import inspect
    import io
    import matplotlib.pyplot as plt
    from edes.utils.plotting import plot_ax

    d1 = {k: v.default for k, v in inspect.signature(ft_v1).parameters.items()
          if v.default is not inspect.Parameter.empty}
    a = {**d1, **kw}
    unknown = set(kw) - set(d1)
    if unknown:
        raise TypeError(f"ft_v2: unknown argument(s) {sorted(unknown)}")
    save, dpi, quiet, memo = a["save"], a["dpi"], a["quiet"], a["memo"]
    time_unit, power_unit = a["time_unit"], a["power_unit"]
    to_s = C._unit_scale(time_unit, "s")
    k_w = _w_to(power_unit)
    band_hz = (float(a["band_mhz"][0]) * 1e6, float(a["band_mhz"][1]) * 1e6)
    for nm, w in (("det_t", det_t), ("base_t", base_t)):
        if w is None or isinstance(w, str):
            if nm == "det_t" and w not in ("trigger", "zoom"):
                raise ValueError("det_t: 'trigger', 'zoom' or (t0, t1)")
            continue
        if not float(w[1]) > float(w[0]):
            raise ValueError(f"{nm} {w}: need t0 < t1")
    if not oob_tol >= 0 or not snr_min > 0:
        raise ValueError("snr_min must be > 0 and oob_tol >= 0")

    out = ft_v1(rid, **{**kw, "save": None, "mark_bg": kw.get("mark_bg", True)})
    if out is None:
        return None
    mark_bg = kw.get("mark_bg", True)
    out["fig_oob"], out["oob"] = None, []

    def _cap_add(fig, *sentences):
        """add sentences to a figure's caption (before its last 'Analysis ...' one), as ft_v2"""
        cap = getattr(fig, "_ft_caption", None) if fig is not None else None
        if cap is None:
            return
        num, lead, parts = cap
        parts = [p.replace("Analysis ft_v1", "Analysis ft_v2") for p in parts]
        k = len(parts) - 1 if parts and parts[-1].startswith("Analysis") else len(parts)
        fig_caption(fig, num, lead, parts[:k] + [x for x in sentences if x] + parts[k:])

    for f_ in (out.get("fig_freq"), out.get("fig_time"), out.get("fig_win")):
        _cap_add(f_)                             # ft_v1 drew them: label them as ft_v2 figures

    # the same captures ft_v1 used, in the same order
    specs = [sp for sp in C._norm_run_specs(rid, events=a["events"])]
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        _resolve_events(specs, what="ft_v2")
    caps = {(int(sp["rid"]), C._event_number(m["npz"])): (sp["run"], m)
            for sp in specs for m in sp["ev"]}
    rows = []
    for e in out["events"]:
        run, m = caps[(int(e["rid"]), int(e["event"]))]
        lo = lo_hz(run, a["lo_mhz"])
        ident = (int(e["rid"]), str(m["npz"]))

        def _split(run=run, m=m, lo=lo):
            z, fs, t0 = load_iq(run, m, tlim=a["tlim"], time_unit=time_unit)
            r = inout_band_trace(z, fs, lo, band_hz, sideband=a["sideband"],
                                 nseg=int(a["decimation"]), guard_hz=oob_guard_mhz * 1e6,
                                 edge_frac=oob_edge_frac, t0=t0)
            r["t_rec"] = (t0, t0 + len(z) / fs)
            del z
            return r
        tr = _ft_memo(memo, ("inout", ident, band_hz, lo, a["sideband"], int(a["decimation"]),
                             float(oob_guard_mhz), float(oob_edge_frac), a["tlim"], time_unit),
                      _split)
        t_trig = trigger_time_s(run, m)
        det, base, note = _ft_v2_windows(
            det_t if isinstance(det_t, str) else (det_t[0] * to_s, det_t[1] * to_s),
            None if base_t is None else (base_t[0] * to_s, base_t[1] * to_s),
            t_trig, _persist_s(run), (e["zoom_t"][0] * to_s, e["zoom_t"][1] * to_s),
            tr["t_rec"])
        st = signal_test(tr, det, base, snr_min=snr_min, oob_tol=oob_tol)
        pw = lambda c2: None if c2 is None else float(counts2_to_w(c2) * k_w)
        res = {"rid": int(e["rid"]), "event": int(e["event"]), "label": e["label"],
               "verdict": st["verdict"], "snr": st["snr"], "oob_ratio": st["oob_ratio"],
               "leak": st["leak"], "oob_sigma": st.get("oob_sigma"),
               "det": [x / to_s for x in st["det"]], "base": [x / to_s for x in st["base"]],
               "p_in_base": pw(st.get("pin_base_c2")), "p_in_det": pw(st.get("pin_det_c2")),
               "p_oob_base": pw(st.get("poob_base_c2")), "p_oob_det": pw(st.get("poob_det_c2")),
               "unit": power_unit, "snr_min": snr_min, "oob_tol": oob_tol,
               "bw_oob_mhz": tr["bw_oob"] / 1e6, "note": note}
        rk = C.run_kind(run)
        res.update(background=rk["background"], kind=rk["kind"], tip_on_V=rk["tip_on_V"],
                   tip_off_V=rk["tip_off_V"])
        if res["p_oob_det"] is not None:
            res["d_oob"] = res["p_oob_det"] - res["p_oob_base"]
            res["d_in"] = res["p_in_det"] - res["p_in_base"]
        e["oob"] = res
        out["oob"].append(res)
        rows.append((e, tr, res))
        aw = awg_wave(run) if awg else None
        e["awg"] = res["awg"] = None
        if aw is not None:
            # the AWG starts on the tip-off TTL edge = trigger + switch_delay_us (0 in the
            # "scan + DDR4 window" mode, e.g. 1000 us from RID 12656 on)
            sw_dly = float(_drive_fields(run).get("switch_delay_us") or 0.0) * 1e-6
            t_edge = ((t_trig or 0.0) + sw_dly) / to_s
            e["_awg_xy"] = (t_edge + aw["t_s"] / to_s, aw["rel_p"])
            i_min = int(np.argmin(aw["rel_p"]))
            low = aw["t_s"][aw["rel_p"] <= aw["rel_p"].min() + 0.5 * (1 - aw["rel_p"].min())]
            e["awg"] = res["awg"] = {
                "V_hold": aw["V_hold"], "V_dip": aw["V_dip"], "dip_db": aw["dip_db"],
                "rel_p_min": float(aw["rel_p"][i_min]), "profile": aw["profile"],
                "t_edge": t_edge, "t_min": t_edge + float(aw["t_s"][i_min]) / to_s,
                "t_half": [t_edge + float(low[0]) / to_s, t_edge + float(low[-1]) / to_s],
                "t_end": t_edge + float(aw["t_s"][-1]) / to_s}

    # ---- AWG attenuator curve on the time panels of figure 2 --------------------------------
    axs_t = out.get("axes_time")
    if axs_t is not None and any(e.get("_awg_xy") for e in out["events"]):
        for (af, az), e in zip(axs_t, out["events"]):
            xy = e.get("_awg_xy")
            if xy is None:
                continue
            for ax in (af, az):
                x0, x1 = ax.get_xlim()
                tx = np.concatenate([[min(x0, xy[0][0])], xy[0], [max(x1, xy[0][-1])]])
                ty = np.concatenate([[1.0], xy[1], [1.0]])
                axr = ax.twinx()
                plot_ax(axr, tx, ty, color=AWG_COLOR, lw=1.6, zorder=4)
                axr.set_xlim(x0, x1)
                axr.set_ylim(0, 1.4)            # hold level below the panel labels
                axr.set_yticks([0, 0.5, 1])
                axr.set_ylabel("trap RF (rel.)", color=AWG_COLOR, fontsize=12)
                axr.tick_params(axis="y", colors=AWG_COLOR)
        aw_txt = "; ".join(
            (f"{e['short']}: " if len(out["events"]) > 1 else "")
            + f"AWG {e['awg']['V_hold']:g} → {e['awg']['V_dip']:g} V, {e['awg']['dip_db']:+.1f} dB, "
              f"minimum {e['awg']['rel_p_min']:.2f}"
            for e in out["events"] if e.get("awg"))
        _cap_add(out.get("fig_time"),
                 "Black (right axis): trap-RF power after the AWG-driven ZX73 attenuator relative to "
                 "its power at V_hold (in-situ calibration), t = 0 of the AWG at the tip-off TTL edge; "
                 + aw_txt)

    # ---- background runs (noise=): their in-band / out-of-band TRACES, averaged over captures --
    # aligned at each capture's own trigger, on the same STFT blocks as the signal test
    bgt = None
    noise = a.get("noise")
    if bg_trace and noise is not None and not (isinstance(noise, str) and noise == "self"):
        items = noise if isinstance(noise, (list, tuple)) and not (
            len(noise) == 2 and isinstance(noise[1], (list, tuple))) else [noise]
        traces, rids_bg = [], []
        for it in items:
            rid_b, evs_b = (it if isinstance(it, (list, tuple)) else (it, a.get("noise_events")))
            with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
                run_b = C.load_run(int(rid_b))
                caps_b = C._select_events(run_b, evs_b)
            lo_b = lo_hz(run_b, a["lo_mhz"])
            for m_b in caps_b:
                def _split_b(run=run_b, m=m_b, lo=lo_b):
                    z, fs, t0 = load_iq(run, m, tlim=a["tlim"], time_unit=time_unit)
                    r = inout_band_trace(z, fs, lo, band_hz, sideband=a["sideband"],
                                         nseg=int(a["decimation"]), guard_hz=oob_guard_mhz * 1e6,
                                         edge_frac=oob_edge_frac, t0=t0)
                    r["t_rec"] = (t0, t0 + len(z) / fs)
                    del z
                    return r
                trb = _ft_memo(memo, ("inout", (int(rid_b), str(m_b["npz"])), band_hz, lo_b, a["sideband"],
                                      int(a["decimation"]), float(oob_guard_mhz), float(oob_edge_frac),
                                      a["tlim"], time_unit), _split_b)
                ok = (trb["p_in"] + trb["p_oob"]) > 0              # ring-gap blocks carry no data
                traces.append((trb["t"] - trigger_time_s(run_b, m_b),
                               np.where(ok, trb["p_in"], np.nan), np.where(ok, trb["p_oob"], np.nan)))
            rids_bg.append(int(rid_b))
        if traces:
            tg = traces[0][0]
            P_in = np.array([np.interp(tg, t_, p_, left=np.nan, right=np.nan) for t_, p_, _ in traces])
            P_oob = np.array([np.interp(tg, t_, q_, left=np.nan, right=np.nan) for t_, _, q_ in traces])
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bgt = {"rids": rids_bg, "n": len(traces), "t_rel_s": tg,
                       "p_in_c2": np.nanmean(P_in, 0), "p_oob_c2": np.nanmean(P_oob, 0)}
            lab_bg = "background mean (RID %s, %d capture%s)" % (
                ", ".join(map(str, rids_bg)), bgt["n"], "s" if bgt["n"] > 1 else "")
            axs_t = out.get("axes_time")
            if axs_t is not None:
                for (af, az), e in zip(axs_t, out["events"]):
                    t0e = e.get("t_trig") or 0.0
                    for ax in (af, az):
                        xl = ax.get_xlim()
                        ax.plot(bgt["t_rel_s"] / to_s + t0e, counts2_to_w(bgt["p_in_c2"]) * k_w,
                                color=BG_TRACE_COLOR, lw=1.0, alpha=0.8, zorder=1.5,
                                label="background" if ax is af else None)
                        ax.set_xlim(*xl)
                    af.legend(loc="lower right", fontsize=11)
                _cap_add(out.get("fig_time"), "Grey: %s, aligned at its trigger" % lab_bg)
    out["bg_trace"] = None if bgt is None else {
        "rids": bgt["rids"], "n": bgt["n"], "t_rel": bgt["t_rel_s"] / to_s,
        "p_in": counts2_to_w(bgt["p_in_c2"]) * k_w, "p_oob": counts2_to_w(bgt["p_oob_c2"]) * k_w,
        "unit": power_unit, "time_unit": time_unit}

    # ---- figure 4: in-band / out-of-band power relative to the baseline --------------------
    if rows:
        if a["big_font"]:
            from edes.utils.plotting import big_plt_font
            big_plt_font()
        n = len(rows)
        fig4, axs = plt.subplots(n, 2, figsize=(16, 2.0 + 2.6 * n), squeeze=False,
                                 layout="constrained")
        for (e, tr, res), (a1, a2) in zip(rows, axs):
            tb = tr["t"]
            k = max(1, int(round(rel_bin * to_s / (tb[1] - tb[0])))) if len(tb) > 1 else 1
            nn = (len(tb) // k) * k
            tt = tb[:nn].reshape(-1, k).mean(1) / to_s
            for ax, key, base_key, col, title in (
                    (a1, "p_in", "p_in_base", "C0", "(a) in-band"),
                    (a2, "p_oob", "p_oob_base", OOB_COLOR, "(b) out-of-band")):
                b = res[base_key]
                okb = ((tr["p_in"] + tr["p_oob"]) > 0)[:nn].reshape(-1, k).all(1)   # ring-gap blocks: no data
                y = np.where(okb, tr[key][:nn].reshape(-1, k).mean(1), np.nan)
                if b:
                    y = counts2_to_w(y) * k_w / b
                ax.axvspan(*res["base"], color=BASE_COLOR, alpha=0.25, lw=0, zorder=0)
                ax.axvspan(*res["det"], color=DET_COLOR, alpha=0.30, lw=0, zorder=0.5)
                if e.get("t_trig") is not None:
                    ax.axvline(e["t_trig"], color=TRIGGER_COLOR, ls="--", lw=1.2, zorder=3)
                if key == "p_in":
                    ax.axhline(snr_min, color="C3", ls=":", lw=1.2, zorder=2)
                else:
                    ax.axhspan(1 - oob_tol, 1 + oob_tol, color=OOB_COLOR, alpha=0.12, lw=0,
                               zorder=0.2)
                ax.axhline(1, color="0.3", lw=0.8, zorder=1)
                plot_ax(ax, tt, y, color=col, lw=a["lw"], zorder=2)
                if bgt is not None:
                    # background mean, binned like the event, relative to ITS baseline (the event's
                    # baseline window, taken relative to the trigger)
                    tq = bgt["t_rel_s"]
                    kq = max(1, int(round(rel_bin * to_s / (tq[1] - tq[0])))) if len(tq) > 1 else 1
                    nq = (len(tq) // kq) * kq
                    yq = bgt[key + "_c2"][:nq].reshape(-1, kq)
                    tqb = tq[:nq].reshape(-1, kq).mean(1)
                    t0e = (e.get("t_trig") or 0.0) * to_s
                    bw = ((tq >= res["base"][0] * to_s - t0e) & (tq <= res["base"][1] * to_s - t0e)
                          & np.isfinite(bgt[key + "_c2"]))
                    if bw.sum() > 1:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            yq = np.nanmean(yq, 1) / np.nanmean(bgt[key + "_c2"][bw])
                        ax.plot((tqb + t0e) / to_s, yq, color=BG_TRACE_COLOR, lw=1.2, alpha=0.9, zorder=1.8,
                                label="background")
                        if key == "p_in":
                            ax.legend(loc="upper right", fontsize=10)
                ax.set_xlim(tt[0], tt[-1]) if len(tt) > 1 else None
                ax.set_ylabel("P / P$_\\mathrm{base}$")
                if e is rows[0][0]:
                    ax.set_title(title)
            if e.get("_awg_xy") is not None:
                # trap-RF power after the VA (AWG), right axis, as on the time panels
                ax_, ay_ = e["_awg_xy"]
                for ax in (a1, a2):
                    xl = ax.get_xlim()
                    axr = ax.twinx()
                    axr.plot(np.concatenate([[min(xl[0], ax_[0])], ax_, [max(xl[1], ax_[-1])]]),
                             np.concatenate([[1.0], ay_, [1.0]]), color=AWG_COLOR, lw=1.4, zorder=4)
                    axr.set_xlim(*xl)
                    axr.set_ylim(0, 1.4)
                    axr.set_yticks([0, 0.5, 1])
                    axr.set_ylabel("trap RF (rel.)", fontsize=12)
            if n > 1:                   # which event this row is, and its verdict
                a1.text(0.01, 0.95, f"{e['short']}: {res['verdict']}", transform=a1.transAxes,
                        ha="left", va="top", fontsize=12,
                        color="C2" if res["verdict"] == "signal" else "C3",
                        bbox=dict(fc="w", ec="none", alpha=0.75))
        axs[-1, 0].set_xlabel(f"time in capture ({time_unit})")
        axs[-1, 1].set_xlabel(f"time in capture ({time_unit})")
        tag = a["prefix"] or _tag(rid)
        bwo = rows[0][2]["bw_oob_mhz"]
        f_ = lambda x, p=3: "-" if x is None else f"{x:.{p}g}"
        res_txt = []
        for e, _, res in rows:
            bg_note = ((" (background run: no electrons, so a false trigger)" if res["verdict"] == "signal"
                        else " (background run)") if (mark_bg and res.get("background")) else "")
            res_txt.append((f"{e['short']}: " if n > 1 else "")
                           + f"SNR {f_(res['snr'])}, P_oob(det)/P_oob(base) {f_(res['oob_ratio'], 5)}, "
                             f"ΔP_oob/ΔP_in {f_(res['leak'])}, verdict {res['verdict']}{bg_note}")
        det_desc = ("the trigger condition" if det_t == "trigger" else "the time zoom"
                    if det_t == "zoom" else "the given window")
        if n == 1:
            v = rows[0][2]["verdict"]
            fig4.suptitle(f"RID {tag}: {v}" + (" (background run)" if mark_bg and rows[0][2].get("background")
                                               else ""), fontsize=15,
                          color="C2" if v == "signal" else "C3")
        else:
            fig4.suptitle(f"RID {tag}: signal test", fontsize=15)
        fig_caption(fig4, 4, "Real-signal test, in-band vs out-of-band power", [
            f"(a) In-band power ({a['band_mhz'][0]:g}–{a['band_mhz'][1]:g} MHz) and (b) out-of-band "
            f"power (everything outside the band ± {oob_guard_mhz:g} MHz, {bwo:.0f} MHz in total), each "
            f"relative to its mean in the baseline window (grey shading), in {rel_bin:g} {time_unit} bins",
            f"Red shading: detection window ({det_desc}); red dashed line: trigger",
            f"A real signal needs SNR ≥ {snr_min:g} (dotted line in a) and the out-of-band power within "
            f"± {100 * oob_tol:g} % (orange band in b)",
            "; ".join(res_txt),
            ("Black (right axis): trap-RF power after the attenuator relative to V_hold"
             if any(e.get("_awg_xy") is not None for e, _, _ in rows) else None),
            (f"Grey line: background mean (RID {', '.join(map(str, bgt['rids']))}, {bgt['n']} capture"
             f"{'s' if bgt['n'] > 1 else ''}) relative to its own baseline" if bgt is not None else None),
            (run_kind_line(out["run_kind"]) if mark_bg and out.get("run_kind") else None),
            "Analysis ft_v2"])
        out["fig_oob"] = fig4

    for e in out["events"]:
        e.pop("_awg_xy", None)

    if not quiet:
        print(f"\n[ft_v2] signal test: SNR >= {snr_min:g} and |P_oob ratio - 1| <= {oob_tol:g}; "
              f"powers in {power_unit}")
        for r in out["oob"]:
            f = lambda x, p=4: "-" if x is None else f"{x:.{p}g}"
            print(f"  {r['label']:34s} {r['verdict'] + (' [BG]' if r.get('background') else ''):15s} "
                  f"SNR {f(r['snr'])}  "
                  f"P_oob ratio {f(r['oob_ratio'], 5)}  ΔP_oob {f(r.get('d_oob'))}  "
                  f"ΔP_in {f(r.get('d_in'))}  leak {f(r['leak'])}  det {f(r['det'][0])}–"
                  f"{f(r['det'][1])}  base {f(r['base'][0])}–{f(r['base'][1])} {time_unit}"
                  + (f"  ({r['note']})" if r["note"] else ""))

    _ft_v2_captions(out, a, snr_min, oob_tol, rel_bin, mark_bg)
    _ft_v2_uniform(out)

    if save:
        tag = a["prefix"] or _tag(rid)
        d_out = os.path.expanduser(str(save))
        os.makedirs(d_out, exist_ok=True)
        for fig, name in ((out["fig_freq"], f"ft_v2_freq_{tag}.png"),
                          (out["fig_time"], f"ft_v2_time_{tag}.png"),
                          (out["fig_win"], f"ft_v2_win_{tag}.png"),
                          (out["fig_oob"], f"ft_v2_oob_{tag}.png")):
            if fig is None:
                continue
            path = os.path.join(d_out, name)
            fig.savefig(path, dpi=dpi)
            out["saved"].append(path)
            if not quiet:
                print(f"saved {path}")
    return out


# --------------------------------------------------------------------------- #
#  drive_info: everything about the programmed + measured drive of one run
# --------------------------------------------------------------------------- #
def _drive_fields(run):
    """the run's ``pulse_*`` / ``switch_*`` settings: status config, overridden by
    ``rfsoc_pulse_spec`` (what the host actually programmed)"""
    cfg = dict((run["rfsoc"].get("rfsoc_status") or {}).get("config") or {})
    spec = run["rfsoc"].get("rfsoc_pulse_spec")
    if isinstance(spec, dict):
        cfg.update(spec)
    return cfg


def drive_bursts(run, m=None):
    """The programmed drive bursts on the capture time axis [ms]:
    ``[{"k", "t_on", "t_off", "f0", "f1" (MHz, chirp start/end), "gain"}]``,
    shifted by :func:`trigger_time_s` (the sequence starts at the trigger).
    ``gain`` = ``pulse_voltage`` x ``pulse_repeat_gain_scales[k % n]`` (fraction
    of DAC full scale). Empty when no drive was programmed."""
    run = _as_run(run)
    c = _drive_fields(run)
    if not c or float(c.get("pulse_voltage") or 0) <= 0 or not c.get("pulse_freq"):
        return []
    t0 = trigger_time_s(run, m) * 1e3 + float(c.get("pulse_initial_delay_us") or 0) / 1e3
    on = float(c.get("pulse_on_us") or c.get("pulse_length_us") or 0) / 1e3
    off = float(c.get("pulse_off_us") or 0) / 1e3
    reps = max(1, int(c.get("pulse_repeats") or 1))
    offs = [float(x) for x in (c.get("pulse_repeat_freq_offsets_mhz") or [])]
    gsc = [float(x) for x in (c.get("pulse_repeat_gain_scales") or [])]
    cs = float(c.get("pulse_chirp_start_offset_mhz") or 0)
    ce = float(c.get("pulse_chirp_stop_offset_mhz") or 0)
    f = float(c["pulse_freq"])
    v = float(c["pulse_voltage"])
    out = []
    for k in range(reps):
        fk = f + (offs[k % len(offs)] if offs else 0.0)
        a = t0 + k * (on + off)
        out.append({"k": k + 1, "t_on": a, "t_off": a + on, "f0": fk + cs, "f1": fk + ce,
                    "gain": v * (gsc[k % len(gsc)] if gsc else 1.0)})
    return out


def _switch_spans(run, m=None):
    """TTL switch HIGH spans [ms] on the capture axis (from the trigger)"""
    c = _drive_fields(run)
    if int(c.get("switch_pin", -1) if c.get("switch_pin") is not None else -1) < 0:
        return []
    on = float(c.get("switch_on_us") or 0) / 1e3
    if on <= 0:
        return []
    t = trigger_time_s(run, m) * 1e3 + float(c.get("switch_delay_us") or 0) / 1e3
    if c.get("switch_hold_after_event"):
        # 2026-11-28: held TTL (forced-window flow): HIGH from the edge until the host's next arm, i.e. past the
        # window end; switch_on_us (1 us) is only a placeholder -> draw it to the window end
        return [(t, trigger_time_s(run, m) * 1e3 + float(c.get("window_us") or 0) / 1e3)]
    off = float(c.get("switch_off_us") or 0) / 1e3
    return [(t + k * (on + off), t + k * (on + off) + on)
            for k in range(max(1, int(c.get("switch_repeats") or 1)))]


def _programmed_amplitude(run, bursts, t_ms):
    """programmed amplitude (fraction of full scale) vs capture time [ms]; burst
    shapes from pulse_sequence.PulseSpec when importable, flat otherwise"""
    g = np.zeros_like(t_ms)
    segs = None
    try:
        import sys
        if C.ARTIQ_MODULES not in sys.path:
            sys.path.insert(0, C.ARTIQ_MODULES)
        from pulse_sequence import PulseSpec
        ps = PulseSpec.from_config_fields(_drive_fields(run))
        segs = [(i, ps.burst_segments(peak_gain=ps.gain_for_repeat(i)))
                for i in range(len(bursts))]
    except Exception:
        pass
    for b in bursts:
        if segs is None:
            g[(t_ms >= b["t_on"]) & (t_ms <= b["t_off"])] = b["gain"]
            continue
        for (a0, a1, g0, g1) in segs[b["k"] - 1][1]:
            u, w = b["t_on"] + a0 / 1e3, b["t_on"] + a1 / 1e3
            sel = (t_ms >= u) & (t_ms <= w)
            g[sel] = g0 + (g1 - g0) * (t_ms[sel] - u) / max(w - u, 1e-12)
    return g


def drive_info(run, event=None, lo_mhz=None, sideband=-1, step_us=20.0,
               seg_ms=2.0, big_font=True, measure=True, quiet=True):
    """**Everything about the drive of one run, in one figure.**

    Programmed (from the run's config / ``rfsoc_pulse_spec``): every burst's
    on/off time on the capture axis (the sequence starts at the trigger,
    :func:`trigger_time_s`), carrier (per-burst offsets, chirp start/end) and
    amplitude (``pulse_voltage`` x per-burst gain scale, burst shape), the TTL
    switch HIGH spans, the record's pre-trigger part. Measured from capture
    ``event`` (default the first usable one): the drive crosstalk envelope
    (power within the programmed carriers ± 0.3 MHz, ``step_us`` bins, dB re
    its 10th percentile), its rising edges, and per burst the strongest line
    near the programmed carrier (``seg_ms`` from the burst's middle, Hann FFT):
    frequency and level in dBm, plotted against the programmed amplitude
    (a slope-1 dashed line = level following the gain).

    Returns ``{"fig", "bursts" (programmed + measured per burst), "trigger_ms",
    "switch", "edges_ms", "settings", "event"}``; ``fig`` is a plain text figure
    when the run has no drive."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import plot_ax

    run = _as_run(run)
    evs = _events(run, event)
    m = evs[0] if evs else None
    bursts = [dict(b) for b in drive_bursts(run, m)]
    t_trig = trigger_time_s(run, m) * 1e3
    c = _drive_fields(run)
    sw = _switch_spans(run, m)
    keys = ("dac_pulse", "pulse_freq", "pulse_voltage", "pulse_initial_delay_us",
            "pulse_on_us", "pulse_off_us", "pulse_repeats", "pulse_shape",
            "pulse_ramp_us", "pulse_ramp_start_frac", "pulse_repeat_gain_scales",
            "pulse_repeat_freq_offsets_mhz", "pulse_chirp_start_offset_mhz",
            "pulse_chirp_stop_offset_mhz", "pulse_chirp_step_us", "pulse_blocking",
            "pulse_when_disarmed", "switch_pin", "switch_delay_us", "switch_on_us",
            "switch_off_us", "switch_repeats", "ring_pre_us", "window_us", "read_freq")
    settings = {k: c.get(k) for k in keys if c.get(k) not in (None, [], "")}
    n_samp = (m or {}).get("n_samples")
    fs = (_capture_fs(run, m) if m is not None else C.F_OUT_MHZ * 1e6)
    t_rec = (n_samp / fs * 1e3) if n_samp else None
    out = {"fig": None, "bursts": bursts, "trigger_ms": t_trig, "switch": sw,
           "edges_ms": [], "settings": settings,
           "event": None if m is None else C._event_number(m["npz"])}

    env = None
    if measure and bursts and m is not None:
        lo = lo_hz(run, lo_mhz)
        fl = min(min(b["f0"], b["f1"]) for b in bursts) - 0.3
        fh = max(max(b["f0"], b["f1"]) for b in bursts) + 0.3
        z, fs, _ = load_iq(run, m)
        nb = max(8, int(round(step_us * 1e-6 * fs)))
        y = band_filter(z.copy(), fs, (fl * 1e6, fh * 1e6), lo=lo, sideband=sideband)
        p = np.abs(y) ** 2
        del y
        n = p.size // nb * nb
        te = (np.arange(n // nb) + 0.5) * nb / fs * 1e3
        pe = 10 * np.log10(np.maximum(p[:n].reshape(-1, nb).mean(1), 1e-12))
        del p
        ref = float(np.percentile(pe, 10))
        pe -= ref
        top = float(np.percentile(pe, 99.5))
        if top > 6:
            on = _schmitt(pe, 0.4 * top, 0.6 * top)
            out["edges_ms"] = [float(x) for x in te[1:][np.diff(on.astype(int)) == 1]]
        env = (te, pe)
        dbm0 = float(counts2_to_dbm(1.0))
        for b in bursts:
            # segments of seg_ms along the burst (one for a short burst, up to 30
            # for a long one, e.g. a chirp), each searched around the carrier
            # programmed for its middle; the middle segment gives f_meas/dbm_meas
            dur = b["t_off"] - b["t_on"] - 0.2
            ln = min(seg_ms, dur)
            if ln <= 0.02:
                continue
            nseg = int(np.clip(dur // seg_ms, 1, 30))
            mids = (b["t_on"] + 0.1 + ln / 2 + np.arange(nseg) * (dur - ln) / max(1, nseg - 1)
                    if nseg > 1 else [0.5 * (b["t_on"] + b["t_off"])])
            rate = (b["f1"] - b["f0"]) / max(b["t_off"] - b["t_on"], 1e-9)   # MHz/ms
            track = []
            for mid in mids:
                i0, i1 = int((mid - ln / 2) * 1e-3 * fs), int((mid + ln / 2) * 1e-3 * fs)
                if i0 < 0 or i1 > z.size:
                    continue
                w = np.hanning(i1 - i0)
                F = np.fft.fft(z[i0:i1] * w)
                frf = (lo + sideband * np.fft.fftfreq(i1 - i0, 1 / fs)) / 1e6
                fc = b["f0"] + rate * (mid - b["t_on"])
                sel = np.abs(frf - fc) <= abs(rate) * ln / 2 + 0.05
                if not sel.any():
                    continue
                j = int(np.argmax(np.abs(F[sel])))
                track.append((float(mid), float(frf[sel][j]), float(
                    10 * np.log10(np.abs(F[sel][j]) ** 2 / w.sum() ** 2) + dbm0)))
            if track:
                b["track"] = track
                _, b["f_meas"], b["dbm_meas"] = track[len(track) // 2]
        del z

    with C._rc(big_font=big_font):
        if not bursts:
            fig = plt.figure(figsize=(12, 3))
            fig.text(0.02, 0.5, f"RID {run['rid']}: no drive programmed "
                     f"(pulse_voltage {c.get('pulse_voltage')!r}, pulse_freq "
                     f"{c.get('pulse_freq')!r})", fontsize=14, va="center")
            out["fig"] = fig
            return out
        fig = plt.figure(figsize=(18, 12), layout="constrained")
        gs = fig.add_gridspec(3, 2, width_ratios=[2.2, 1])
        ax_a = fig.add_subplot(gs[0, 0])
        ax_f = fig.add_subplot(gs[1, 0], sharex=ax_a)
        ax_e = fig.add_subplot(gs[2, 0], sharex=ax_a)
        ax_g = fig.add_subplot(gs[0:2, 1])
        ax_t = fig.add_subplot(gs[2, 1])
        t_end = t_rec or (bursts[-1]["t_off"] + 2)
        tt = np.linspace(0, max(t_end, bursts[-1]["t_off"] + 1), 20000)
        for ax in (ax_a, ax_f, ax_e):
            if t_trig > 0:
                ax.axvspan(0, t_trig, color="0.85", lw=0, zorder=0)
                ax.axvline(t_trig, color=TRIGGER_COLOR, ls="--", lw=1.5, zorder=3)
            for u, v in sw:
                ax.axvspan(u, v, ymin=0.96, ymax=1.0, color="C3", alpha=0.5, lw=0)
            if t_rec:
                ax.axvline(t_rec, color="k", lw=1, zorder=3)
        plot_ax(ax_a, tt, _programmed_amplitude(run, bursts, tt), color="C0", lw=1.2)
        ax_a.set_ylabel("programmed amplitude\n[fraction of DAC full scale]")
        ax_a.set_ylim(0, max(b["gain"] for b in bursts) * 1.25)
        ax_a.set_title("(1) programmed amplitude")
        for b in bursts:
            plot_ax(ax_f, [b["t_on"], b["t_off"]], [b["f0"], b["f1"]], color="C0", lw=3)
        fm = [(t, f) for b in bursts for (t, f, _) in b.get("track", [])]
        if fm:
            plot_ax(ax_f, *zip(*fm), "o", color="C1", ms=5, label="measured line")
            ax_f.legend(loc="best", fontsize=11)
        ax_f.set_ylabel("drive frequency [MHz]")
        ax_f.set_title("(2) carrier: programmed (blue), measured (orange)")
        if env is not None:
            plot_ax(ax_e, env[0], env[1], color="C1", lw=0.8)
            for b in bursts:
                ax_e.axvspan(b["t_on"], b["t_off"], color=DRIVE_COLOR, alpha=0.12, lw=0)
            ax_e.set_ylabel("drive crosstalk\n[dB re 10th pct]")
            ax_e.set_title(f"(3) measured crosstalk, event {out['event']}"
                           + (f" (first rising edge {out['edges_ms'][0]:.3f} ms)"
                              if out["edges_ms"] else ""))
        else:
            ax_e.text(0.5, 0.5, "no capture to measure", transform=ax_e.transAxes,
                      ha="center")
        ax_e.set_xlabel("time in capture [ms]")
        ax_e.set_xlim(0, tt[-1])
        # level vs programmed amplitude, one series per carrier
        meas = [b for b in bursts if "dbm_meas" in b]
        if meas and len({round(b["gain"], 6) for b in bursts}) == 1:
            # one amplitude: level vs frequency instead (e.g. along a chirp)
            tr = sorted((f, d) for b in meas for (_, f, d) in b["track"])
            plot_ax(ax_g, [x[0] for x in tr], [x[1] for x in tr], "o-", color="C1", ms=5)
            ax_g.set_xlabel("measured drive frequency [MHz]")
            ax_g.set_ylabel("measured drive line [dBm, ADC scale]")
            ax_g.set_title(f"(4) line level vs frequency (amplitude {meas[0]['gain']:g})")
            meas = []
        elif meas:
            fr = sorted({round(b["f0"], 4) for b in meas})
            for i, f0 in enumerate(fr):
                bb = [b for b in meas if round(b["f0"], 4) == f0]
                plot_ax(ax_g, [20 * np.log10(b["gain"]) for b in bb], [b["dbm_meas"] for b in bb],
                        "o-", color=f"C{i % 10}", ms=6, label=f"{f0:.3f} MHz")
            g0 = 20 * np.log10(meas[0]["gain"])
            xs = np.array([min(20 * np.log10(b["gain"]) for b in meas),
                           max(20 * np.log10(b["gain"]) for b in meas)])
            if xs[1] > xs[0]:
                plot_ax(ax_g, xs, meas[0]["dbm_meas"] + xs - g0, "--", color="k", lw=1,
                        label="slope 1 (follows the gain)")
            ax_g.legend(fontsize=10, loc="best")
        if meas:
            ax_g.set_xlabel("programmed amplitude [dB re full scale]")
            ax_g.set_ylabel("measured drive line [dBm, ADC scale]")
            ax_g.set_title("(4) line level vs amplitude")
        ax_t.axis("off")
        txt = [f"RID {run['rid']}" + (f" · event {out['event']}" if out["event"] else ""),
               f"trigger {t_trig:.3f} ms" + (f", record {t_rec:.1f} ms" if t_rec else ""),
               f"{len(bursts)} bursts, first {bursts[0]['t_on']:.3f}–{bursts[0]['t_off']:.3f} ms, "
               f"last ends {bursts[-1]['t_off']:.3f} ms"]
        for k, v in settings.items():
            if isinstance(v, list) and len(v) > 6:
                vals = sorted(set(v), key=v.index)
                v = (f"{len(v)} values: " + ", ".join(f"{x:g}" for x in vals[:8])
                     + (" …" if len(vals) > 8 else ""))
            txt.append(f"{k} = {v}")
        ax_t.text(0, 1, "\n".join(txt), va="top", ha="left", family="monospace",
                  fontsize=9.5, transform=ax_t.transAxes)
        fig.suptitle(f"RID {run['rid']} · drive\ngrey = pre-trigger, red dashed = trigger, "
                     f"red bar = TTL switch HIGH, black = record end, green = programmed "
                     f"bursts\n(3) = power at the programmed carriers ±0.3 MHz, {step_us:g} us "
                     f"bins, dB re its 10th percentile", fontsize=12)
        out["fig"] = fig
    if not quiet:
        for b in bursts:
            print(b)
    return out


# --------------------------------------------------------------------------- #
#  circuit-model fit: windowed spectra -> n, Te, fz, Qe of the electrons vs time
# --------------------------------------------------------------------------- #
# ADC counts -> volts for the circuit-model fit (the convention its gain_dB was
# set up with): full scale 32768 counts == vpp/2 V, power |V|^2 / (2 R).
ADC_VPP = 2.0
ADC_FULL_SCALE = 32768
ADC_R_OHM = 50.0


def counts2_to_dbm(p, vpp=ADC_VPP, full_scale_code=ADC_FULL_SCALE,
                   r_ohm=ADC_R_OHM):
    """power per RBW bin in counts² (as :func:`spectrum` returns it) -> dBm at
    the ADC, with full scale ``full_scale_code`` counts = ``vpp/2`` volts into
    ``r_ohm``. This is NOT :data:`DBM_CAL_DB`'s scale: it is the fixed ADC
    conversion the circuit model's ``gain_dB`` is fitted against."""
    v2 = np.asarray(p, float) * (vpp / 2 / full_scale_code) ** 2
    return 10 * np.log10(v2 / (2 * r_ohm) / 1e-3 + 1e-30)


def counts2_to_w(p, vpp=ADC_VPP, full_scale_code=ADC_FULL_SCALE,
                 r_ohm=ADC_R_OHM):
    """counts² -> W at the ADC, on the same scale as :func:`counts2_to_dbm`."""
    return np.asarray(p, float) * (vpp / 2 / full_scale_code) ** 2 / (2 * r_ohm)


def band_power_trace(run, m, band_hz, lo=None, sideband=-1, tlim=None,
                     time_unit="ms", n_points=2000):
    """In-band power vs time of one capture: the record band-filtered to
    ``band_hz`` (RF, Hz), ``|v|²`` averaged in ``n_points`` time bins.

    Returns ``{"t": [s] into the capture, "p_w": [W] at the ADC}`` (the scale
    of :func:`counts2_to_w`)."""
    run = _as_run(run)
    z, fs, t0 = load_iq(run, m, tlim=tlim, time_unit=time_unit)
    y = band_filter(z, fs, band_hz, lo=lo_hz(run) if lo is None else lo,
                    sideband=sideband, overwrite=True)
    del z
    y = (y.real.astype(np.float32) ** 2 + y.imag.astype(np.float32) ** 2)
    t, _, _, mean = _envelope_fs(y, fs, t0, n_points)
    return {"t": t, "p_w": counts2_to_w(mean)}


def _decay_model(model, bg):
    """the decay model as f(x, *params) of the time since the maximum, its
    parameter names, and whether the offset C is fitted (``bg`` None) or held
    at ``bg``."""
    free_c = bg is None
    if model == "single":
        names = ("A", "tau")
        f = lambda x, A, tau, *c: A * np.exp(-x / tau) + (c[0] if c else bg)
    elif model == "double":
        names = ("A1", "tau1", "A2", "tau2")
        f = lambda x, A1, t1, A2, t2, *c: (A1 * np.exp(-x / t1)
                                           + A2 * np.exp(-x / t2)
                                           + (c[0] if c else bg))
    else:
        raise ValueError(f"decay model {model!r}: use 'double' or 'single'")
    return f, names + (("C",) if free_c else ()), free_c


def decay_curve(dc, t):
    """evaluate a :func:`fit_exp_decay` result at times ``t`` [s]."""
    f, _, _ = _decay_model(dc["model"], None if dc["free_c"] else dc["C"])
    return f(np.asarray(t, float) - dc["t0"], *dc["popt"])


def fit_exp_decay(t, p, bg=None, duration=None, frac=0.05, smooth=9,
                  model="double"):
    """Exponential decay of ``p(t)`` from the time of its maximum (of the
    ``smooth``-bin running median) on.

    ``model="double"`` (default)::

        p = A1·exp(-(t - t_max)/tau1) + A2·exp(-(t - t_max)/tau2) + C

    a fast and a slow component (``tau1 < tau2``). On the in-band power of
    RID 11526 a single exponential leaves a systematic residual — too fast at
    first, a long tail it cannot follow — whatever its offset (chi²/dof 1.3
    with C free, 2.3 with C at the background), while two components reach
    chi²/dof 1.05 with no structure left (tau1 ≈ 1 ms, tau2 ≈ 10 ms).
    ``model="single"`` is ``A·exp(-(t - t_max)/tau) + C``.

    ``C`` is held at ``bg`` (the background's in-band level) when it is given
    — the signal decays INTO the background, and freeing C only trades it off
    against the slow component — and fitted otherwise.

    The fit runs for ``duration`` [unit of ``t``] after the maximum, or, with
    ``duration=None``, until the smoothed excess over ``bg`` (default: the last
    tenth of the trace) first drops below ``frac`` of its peak.

    Returns ``{"model", "names", "popt", "perr", "params", "errors", "tau"
    (tau or tau1), "tau_err", "taus", "taus_err", "C", "free_c", "t0", "t1",
    "chi2_red"}`` (times in the unit of ``t``), or None if there is too little
    to fit. :func:`decay_curve` evaluates it."""
    from scipy.ndimage import median_filter
    from scipy.optimize import curve_fit
    t, p = np.asarray(t, float), np.asarray(p, float)
    good = np.isfinite(p)
    t, p = t[good], p[good]
    if len(p) < 8:
        return None
    sm = median_filter(p, size=max(1, int(smooth)), mode="nearest")
    bg_ref = (float(np.median(p[-max(4, len(p) // 10):])) if bg is None
              else float(bg))
    i0 = int(np.argmax(sm))
    if duration is not None:
        i1 = int(np.searchsorted(t, t[i0] + float(duration)))
    else:
        below = np.flatnonzero(sm[i0:] - bg_ref < frac * (sm[i0] - bg_ref))
        i1 = i0 + (int(below[0]) if len(below) else len(p) - i0)
    i1 = min(max(i1, i0 + 8), len(p))
    x, pp = t[i0:i1] - t[i0], p[i0:i1]
    if len(pp) < 8 or sm[i0] <= bg_ref:
        return None
    f, names, free_c = _decay_model(model, bg)
    dx = np.diff(x).mean()
    span = x[-1]
    amp = sm[i0] - bg_ref
    if model == "single":
        p0, lo, hi = [amp, span / 3], [0, dx / 10], [np.inf, 100 * span]
    else:
        p0 = [amp / 2, span / 20, amp / 2, span / 3]
        lo, hi = [0, dx / 10, 0, dx / 10], [np.inf, 100 * span] * 2
    if free_c:
        p0, lo, hi = p0 + [bg_ref], lo + [-np.inf], hi + [np.inf]
    try:
        popt, pcov = curve_fit(f, x, pp, p0=p0, bounds=(lo, hi),
                               maxfev=50000)
    except (RuntimeError, ValueError):
        return None
    perr = np.sqrt(np.diag(pcov))
    if model == "double" and popt[1] > popt[3]:        # tau1 = the fast one
        order = [2, 3, 0, 1] + ([4] if free_c else [])
        popt, perr = popt[order], perr[order]
    # noise from the local scatter, for a goodness-of-fit number
    resid = pp - f(x, *popt)
    sig = np.std(pp - median_filter(pp, size=15, mode="nearest"))
    chi2_red = (float(np.sum((resid / sig) ** 2) / max(1, len(pp) - len(popt)))
                if sig > 0 else np.nan)
    params, errors = dict(zip(names, popt)), dict(zip(names, perr))
    taus = [params[k] for k in ("tau", "tau1", "tau2") if k in params]
    taus_err = [errors[k] for k in ("tau", "tau1", "tau2") if k in errors]
    return {"model": model, "names": names, "popt": popt, "perr": perr,
            "params": params, "errors": errors,
            "tau": taus[0], "tau_err": taus_err[0],
            "taus": np.array(taus), "taus_err": np.array(taus_err),
            "C": params["C"] if free_c else float(bg), "free_c": free_c,
            "t0": t[i0], "t1": t[i1 - 1], "chi2_red": chi2_red}


def background_spectrum(noise, events=None, lo_mhz=None, rbw_khz=5.0,
                        sideband=-1, window="hann", tlim=None, time_unit="ms"):
    """ONE background spectrum: the power mean over every capture of the
    ``noise`` run(s) (``events`` to restrict which), whole capture or ``tlim``.

    Returns ``{"f": RF [Hz], "p": counts² per bin, "sd": spread across
    captures, "rbw", "n": number of captures}``."""
    specs = C._norm_run_specs(noise, events=events)
    _resolve_events(specs, what="background")
    ps, f, rbw = [], None, None
    for sp in specs:
        lo = lo_hz(sp["run"], lo_mhz)
        for m in sp["ev"]:
            try:
                zs, fs, _ = load_iq_windows(sp["run"], m, tlim=tlim,
                                            time_unit=time_unit)
            except (FileNotFoundError, ValueError) as e:
                print(f"[background] RID {sp['rid']} {m['npz']}: {e}")
                continue
            sx = spectrum(zs, fs, lo=lo, rbw_hz=rbw_khz * 1e3, window=window,
                          sideband=sideband, quiet=bool(ps))
            del zs
            if f is not None and (len(sx["f"]) != len(f)
                                  or not np.allclose(sx["f"], f)):
                print(f"[background] RID {sp['rid']} {m['npz']}: different "
                      f"frequency grid — skipped")
                continue
            f, rbw = sx["f"], sx["rbw"]
            ps.append(sx["p"])
    if not ps:
        raise ValueError(f"no usable background capture in {noise!r}")
    ps = np.asarray(ps)
    return {"f": f, "p": ps.mean(0), "sd": ps.std(0), "rbw": rbw,
            "n": len(ps)}


def windowed_spectra(run, m, t_window=0.5, n_windows=30, t_hop=None,
                     tlim=None, time_unit="ms", lo_mhz=None, rbw_khz=5.0,
                     sideband=-1, window="hann"):
    """Spectra of consecutive (possibly overlapping) slices of one capture.

    Each slice is ``t_window`` long; ``n_windows`` of them are spread evenly
    from the start to the end of the capture (or of ``tlim``), or, with
    ``t_hop``, one every ``t_hop`` — all times in ``time_unit``. Every slice is
    the same number of samples, so all spectra share one frequency grid.

    Returns ``{"t_start", "t_center": [s] into the capture, "t_window": [s],
    "f": RF [Hz], "P": counts² per bin (n_windows × n_freq), "rbw", "fs",
    "lo"}``."""
    run = _as_run(run)
    fs = _capture_fs(run, m)
    n_tot = _capture_nsamples(run, m, fs)
    to_s = C._unit_scale(time_unit, "us") * 1e-6
    nwin = int(round(float(t_window) * to_s * fs))
    i0, i1 = 0, n_tot
    if tlim is not None:
        i0 = max(0, int(float(tlim[0]) * to_s * fs))
        i1 = min(n_tot, int(np.ceil(float(tlim[1]) * to_s * fs)))
    if i1 - i0 < nwin:
        raise ValueError(f"t_window={t_window} {time_unit} is longer than the "
                         f"{(i1 - i0) / fs / to_s:g} {time_unit} available")
    if t_hop is not None:
        starts = np.arange(i0, i1 - nwin + 1,
                           max(1, int(round(float(t_hop) * to_s * fs))))
    else:
        starts = np.unique(np.linspace(i0, i1 - nwin, int(n_windows)).astype(int))
    lo = lo_hz(run, lo_mhz)
    rows, sx = [], None
    for z in _load_iq_frames(run, m, starts, nwin):
        sx = spectrum(z, fs, lo=lo, rbw_hz=rbw_khz * 1e3, window=window,
                      sideband=sideband, quiet=bool(rows))
        rows.append(sx["p"])
    if not rows:
        raise ValueError("no window fits inside the capture")
    t0 = starts[:len(rows)] / fs
    return {"t_start": t0, "t_center": t0 + nwin / fs / 2,
            "t_window": nwin / fs, "f": sx["f"], "P": np.vstack(rows),
            "rbw": sx["rbw"], "fs": fs, "lo": lo}


def _per_param(base, values):
    """``base`` as a float array, with every entry of ``values`` that is not
    None put in its place — the per-parameter keywords over the list form."""
    a = np.array(base, float)
    if a.shape != (len(values),):
        raise ValueError(f"expected {len(values)} values, got {list(base)!r}")
    for i, v in enumerate(values):
        if v is not None:
            a[i] = float(v)
    return a


def find_spurs(f, p_dbm, thresh_db=1.0, width_hz=0.5e6, pad_bins=1):
    """bins of a (well-averaged) spectrum that stand more than ``thresh_db``
    above its running median over ``width_hz`` — narrow tones, as opposed to
    the MHz-wide tank and electron lines — widened by ``pad_bins`` each side.
    Meant for the background spectrum, whose scatter is far below 1 dB."""
    from scipy.ndimage import median_filter, binary_dilation
    df = np.median(np.diff(f))
    size = max(3, int(round(width_hz / df)) | 1)
    spur = (np.asarray(p_dbm) - median_filter(p_dbm, size=size,
                                               mode="nearest")) > thresh_db
    if pad_bins and spur.any():
        spur = binary_dilation(spur, iterations=int(pad_bins))
    return spur


def _spur_centres(f, spur):
    """one frequency per contiguous run of spur bins"""
    edges = np.flatnonzero(np.diff(np.r_[0, spur.astype(int), 0]))
    return [f[a:b].mean() for a, b in zip(edges[::2], edges[1::2])]


_FIT_KEYS = ("t_start", "t_center", "t_window", "n", "n_err", "Te", "Te_err",
             "fz_MHz", "fz_err", "Qe", "Qe_err", "rms", "ok", "at_bound",
             "popt", "perr", "fixed", "n_at_Te_upperbound", "n_upperbound",
             "snr_db", "has_signal", "no_line", "power", "power_bg_w",
             "decay")


def fit_circuit_model(rid, noise=None, noise_params=None, events=None,
                      noise_events=None, t_window=0.5, n_windows=30,
                      t_hop=None, tlim=None, time_unit="ms", rbw_khz=50.0,
                      span_mhz=20.0, center_mhz=None, lo_mhz=None, sideband=-1,
                      mask_spurs=True, spur_db=1.0, snr_db=1.0,
                      band_mhz=None, decay_t=None, decay_model="double",
                      start_at_max=True, n_points=2000,
                      window="hann", noise_tlim=None,
                      # n and Te are nearly degenerate: hold one of them
                      fix="Te", Te_upperbound=3000.0, n_fixed=None,
                      ne_upperbound=None, ne_grow=10.0, ne_grow_max=3,
                      # signal fit: start value / lower / upper bound
                      p0_n=None, lo_n=None, hi_n=None,
                      p0_Te=None, lo_Te=None, hi_Te=None,
                      p0_fz=None, lo_fz=None, hi_fz=None,
                      p0_Qe=None, lo_Qe=None, hi_Qe=None,
                      # background fit: start value / lower / upper bound
                      p0_Ta=None, lo_Ta=None, hi_Ta=None,
                      p0_gain_dB=None, lo_gain_dB=None, hi_gain_dB=None,
                      p0_Qr=None, lo_Qr=None, hi_Qr=None,
                      p0_corr_amp=None, lo_corr_amp=None, hi_corr_amp=None,
                      p0_corr_phase=None, lo_corr_phase=None,
                      hi_corr_phase=None,
                      p0_tilt=None, lo_tilt=None, hi_tilt=None,
                      p0_f0=None, lo_f0=None, hi_f0=None,
                      p0=None, lo=None, hi=None, noise_p0=None,
                      noise_lo=None, noise_hi=None,
                      n_restarts=200, model_kw=None, plot=True,
                      drop_bounded=True, n_show=3, big_font=True, lw=1.2,
                      figsize=None, save=None, prefix=None, dpi=150,
                      quiet=False):
    """**Electron number, temperature, frequency and Q vs time**, from a
    windowed FFT of each DDR4 capture fitted with the hot-electron circuit
    model (:func:`edes.modules.detection.detection_utils.hot_electron_signal_dbm`).

    Paste-ready::

        import edes.experiments.analysis.rfsoc_spectrum as S

        out = S.fit_circuit_model(11526, noise=11567,      # signal RID, background RID
                                  t_window=0.5, n_windows=30, time_unit="ms",
                                  rbw_khz=5, span_mhz=20)
        out["t_start"], out["Qe"], out["Qe_err"]          # one capture: flat keys
        out["captures"][k]["Qe"]                          # several: one dict each

    Steps:

    1. the background run (``noise``) is averaged over its captures
       (:func:`background_spectrum`) and fitted with the noise-only model for
       ``NOISE_MODEL_PARAMS`` = ``(Ta, gain_dB, Qr, corr_amp, corr_phase,
       tilt_dB_per_MHz)``. Pass ``noise_params`` (e.g. a previous
       ``out["noise"]["popt"]``) to skip the fit; with ``noise`` as well the
       background is still drawn.
    2. every capture of ``rid`` (``events`` to pick) is cut into ``n_windows``
       slices ``t_window`` long, evenly spread over the capture or ``tlim``
       (``t_hop`` for a fixed hop instead) — :func:`windowed_spectra`.
    3. each slice's spectrum, ``span_mhz`` around ``center_mhz`` (default the
       LO), is fitted for ``(n, Te [K], fz_MHz, Qe)`` with the background
       parameters held fixed: a ``n_restarts``-generation differential
       evolution, then a least-squares polish for the errors.

    Starting values and bounds, one keyword per parameter (``None`` keeps the
    default)::

        S.fit_circuit_model(11526, noise=11567,
                            p0_n=1e5, lo_n=1e3, hi_n=1e6,   # electron number
                            p0_Te=300, hi_Te=5000,          # temperature [K]
                            p0_fz=174.0, lo_fz=170, hi_fz=180,   # [MHz]
                            p0_Qe=30, hi_Qe=1000,           # quality factor
                            p0_Ta=55, hi_gain_dB=120)       # background fit

    signal fit: ``n``, ``Te`` [K], ``fz`` [MHz], ``Qe`` (defaults
    ``SIGNAL_FIT_*`` in detection_utils; ``fz`` defaults to the fitted span,
    starting at its centre); background fit: ``Ta`` [K], ``gain_dB``, ``Qr``, ``corr_amp``,
    ``corr_phase`` [rad], ``tilt`` [dB/MHz], ``f0`` [MHz, the tank resonance]
    (defaults ``NOISE_FIT_*``; ``f0`` starts at the background's maximum and
    is bounded to the fitted span). Each is
    ``p0_<name>``, ``lo_<name>``, ``hi_<name>``. The whole lists can still be
    given as ``p0``/``lo``/``hi`` and ``noise_p0``/``noise_lo``/``noise_hi``;
    a per-parameter keyword overrides its entry. A start value outside its
    bounds is clipped into them.

    Fixing n or Te: the excess power goes roughly as n·Te, so the two cannot
    both be fitted from one spectrum — left free, Te usually runs to a bound
    and n with it. ``fix`` chooses how that is handled:

    ``fix="Te"``  (default) Te is held at ``Te_upperbound`` and (n, fz, Qe)
                  are fitted. The spectra measure n·Te, and Te alone only
                  from BELOW (a low Te needs so many electrons that they
                  visibly load the tank — see :func:`te_profile`); the upper
                  limit is physical, the trap depth along the detected axis.
                  Holding Te there makes n a LOWER bound on the electron
                  number. Too low a Te forces too many electrons and a wrong
                  line shape: on RID 11526 Te = 1000 K misfits the first
                  milliseconds (1.8 dB rms vs 0.9 dB at Te >= 3000 K).
    ``fix=None``  two passes per capture. Pass 1 is the
                  ``fix="Te"`` fit below, and the largest n it finds (over the
                  windows where neither n nor Qe ended on a bound) becomes the
                  upper bound on n. Pass 2 fits all four parameters, with
                  n <= that n_max and Te <= ``Te_upperbound`` — the Te shown
                  in the figure. As with ``fix="n"``, lower ``lo_Te`` if Te
                  must fall far below ``Te_upperbound``.
    ``fix="free"`` one free fit of all four, bounds as given.

    ``fix="n"``   two passes per capture. First Te is held at
                  ``Te_upperbound`` and n is fitted in every window; the
                  largest of those n (over the windows where neither n nor Qe
                  ended on a bound) is the number the hottest allowed electrons
                  need to explain the brightest window. Then n is held at that
                  value and (Te, fz, Qe) are fitted, with Te bounded above by
                  ``Te_upperbound``. ``n_fixed=<number>`` skips the first pass
                  and uses that n instead. Te then has to cover the whole
                  range n did (n_max/n_min, often 10–100×), so lower ``lo_Te``
                  well below the 100 K default, e.g. ``lo_Te=1``.

    ``Te_upperbound`` [K] defaults to 3000 K (the trap's maximum depth);
    it is also the Te upper bound of a free fit. Every Te is relative to the
    tank temperature the noise is calibrated against: ``model_kw`` ``Tr``
    (default 10 K) — Te really means Te·(10 K / Tr). ``ne_upperbound`` likewise is the upper
    bound on n (default ``hi_n``, 1e6). With Te held fixed, the n a window
    needs goes as 1/Te, so a low ``Te_upperbound`` can push it past that
    bound: such a window (n on its upper bound while the line itself, Qe, is
    not) is refitted with the n bound raised ``ne_grow``× (default 10), up to
    ``ne_grow_max`` times (default 3, i.e. 1000× in all; 0 turns it off). The
    bound each window ended with is returned as ``n_upperbound``. A window
    with no line is never raised — no n bound would make it fit. The fixed values are returned per
    capture as ``fixed``, and for ``fix="n"``/``None`` the first pass's n as
    ``n_at_Te_upperbound``.

    ``snr_db`` (default 1): a window is only fitted if, after a ~1 MHz
    running median, it rises at least that far [dB] above the background
    somewhere in the span. Below it the spectrum IS the background, and the fit
    would be decided by the background model's residual rather than by the
    electrons. Returned per window as ``snr_db`` / ``has_signal``.

    The bottom-left panel is the in-band power vs time [nW at the ADC] —
    band-filtered to ``band_mhz`` (default: the fitted span) and averaged in
    ``n_points`` bins, as in :func:`analyze` — with the background's mean
    level and an exponential decay fitted from the power maximum
    (``decay_model="double"``: two components decaying into the background
    level, see :func:`fit_exp_decay`; ``"single"`` for one), for ``decay_t``
    [``time_unit``] or, by default, until the excess falls below 5 % of its
    peak. Returned as ``power`` (``t`` [s], ``p_w`` [W]), ``power_bg_w`` and
    ``decay`` (``taus`` [s], ``taus_err``, ``params``, ...).

    ``start_at_max`` (default on): the spectral windows start at that power
    maximum rather than at the start of the capture (or of ``tlim``) — before
    it the cloud is still loading, and a window straddling the rise is not
    one steady spectrum, so it fits poorly.

    ``rbw_khz`` defaults to 50: the lines are MHz wide, and a 0.5 ms window
    at 5 kHz RBW averages only ~2 FFT segments, i.e. ±3–4 dB of scatter per
    bin (and a bias, since the fit is in dB); 50 kHz gives ~30 averages.
    ``mask_spurs`` (default on) leaves out of every fit the narrow tones
    that stand ``spur_db`` above the background's running median — the
    circuit model has no term for them; returned per capture as ``fit_mask``.

    ``sideband=-1`` (default) is the conjugated DDC the readout uses (the
    notebook's ``I - jQ``).
    ``model_kw`` overrides the fixed circuit constants
    (``HOT_ELECTRON_MODEL_DEFAULTS``: f0, Cr, d, Tr, matching_loss,
    Z_measurement). Spectra are on the ADC-volts dBm scale of
    :func:`counts2_to_dbm`.

    ``at_bound`` (n_windows × 4, in the order n, Te, fz, Qe) marks a fitted
    value left on its bound, whose error bar means nothing; ``ok`` is False
    when any of them is, or the fit failed. With ``drop_bounded`` (default)
    each panel draws a parameter that sits on a bound as a hollow marker
    without an error bar, and leaves out entirely the windows where Qe is on
    its bound (no line left to fit, so fz/n/Te mean nothing there) —
    n and Te are nearly degenerate (the excess power goes roughly as n·Te), so
    Te commonly pins while Qe and fz stay well determined. The arrays keep
    every window. ``n_show`` window spectra (first / middle / last of
    the good ones) are drawn over the background with their fits.

    Returns ``{"noise": background fit dict + "f", "p_dbm", "rbw",
    "captures": [...], "figs": [...], "saved": [...]}``. Each capture dict
    holds ``rid``, ``event``, ``label``, ``t_start``/``t_center`` [s into the
    capture], ``t_window`` [s], ``n``, ``Te`` [K], ``fz_MHz``, ``Qe`` and
    their ``*_err``, ``rms`` [dB], ``ok``, ``popt``/``perr`` (n_windows × 4),
    the fitted spectra ``f``/``P_dbm`` and ``rbw``, and ``fig``/``axes``. With
    a single capture those arrays are also copied to the top level."""
    import edes.modules.detection.detection_utils as U
    model_kw = dict(model_kw or {})
    lo_b = _per_param(U.SIGNAL_FIT_LO if lo is None else lo,
                      (lo_n, lo_Te, lo_fz, lo_Qe))
    hi_b = _per_param(U.SIGNAL_FIT_HI if hi is None else hi,
                      (hi_n, hi_Te, hi_fz, hi_Qe))
    sp0 = _per_param(U.SIGNAL_FIT_P0 if p0 is None else p0,
                     (p0_n, p0_Te, p0_fz, p0_Qe))
    nlo = _per_param(U.NOISE_FIT_LO if noise_lo is None else noise_lo,
                     (lo_Ta, lo_gain_dB, lo_Qr, lo_corr_amp, lo_corr_phase,
                      lo_tilt, lo_f0))
    nhi = _per_param(U.NOISE_FIT_HI if noise_hi is None else noise_hi,
                     (hi_Ta, hi_gain_dB, hi_Qr, hi_corr_amp, hi_corr_phase,
                      hi_tilt, hi_f0))
    if Te_upperbound is not None:
        hi_b[1] = float(Te_upperbound)
    if ne_upperbound is not None:
        hi_b[0] = float(ne_upperbound)
    if fix == "Te" and lo_b[1] >= hi_b[1]:
        # Te is held, so its range only has to contain the held value
        lo_b[1] = hi_b[1] / 10
    Te_ub = hi_b[1]
    fix = None if fix is None else str(fix)
    if fix not in (None, "n", "Te", "free"):
        raise ValueError(f"fix={fix!r}: use None, 'n', 'Te' or 'free'")
    if n_fixed is not None and fix != "n":
        raise ValueError("n_fixed is only used with fix='n'")
    np0 = np.clip(_per_param(U.NOISE_FIT_P0 if noise_p0 is None else noise_p0,
                             (p0_Ta, p0_gain_dB, p0_Qr, p0_corr_amp,
                              p0_corr_phase, p0_tilt, p0_f0)), nlo, nhi)
    for name, a, b in zip(U.SIGNAL_MODEL_PARAMS + U.NOISE_MODEL_PARAMS,
                          np.r_[lo_b, nlo], np.r_[hi_b, nhi]):
        if not a < b:
            raise ValueError(f"{name}: lower bound {a:g} is not below the "
                             f"upper bound {b:g}")
    out = {"noise": None, "captures": [], "figs": [], "saved": []}

    specs = C._norm_run_specs(rid, events=events)
    _resolve_events(specs, what="fit")
    if not specs:
        return out
    center = (float(center_mhz) * 1e6 if center_mhz is not None
              else lo_hz(specs[0]["run"], lo_mhz))
    span = None if span_mhz is None else float(span_mhz) * 1e6

    # ---- 1. background ---------------------------------------------------- #
    bg = None
    if noise is not None:
        b = background_spectrum(noise, events=noise_events, lo_mhz=lo_mhz,
                                rbw_khz=rbw_khz, sideband=sideband,
                                window=window, tlim=noise_tlim,
                                time_unit=time_unit)
        f_b, p_b = _crop(b["f"], b["p"], center, span)
        bg = {"f": f_b, "p_dbm": counts2_to_dbm(p_b), "rbw": b["rbw"],
              "n_captures": b["n"]}
        bg["spur"] = (find_spurs(f_b, bg["p_dbm"], thresh_db=spur_db)
                      if mask_spurs else np.zeros(len(f_b), bool))
        if not quiet and bg["spur"].any():
            print(f"[fit] masking {bg['spur'].sum()} spur bin(s) at "
                  + ", ".join(f"{x/1e6:.3f}" for x in
                              _spur_centres(f_b, bg["spur"])) + " MHz")
    # in-band power vs time: the band (default: the fitted span) and the
    # background's mean level in it, from the first background capture
    band_hz = (tuple(float(x) * 1e6 for x in band_mhz) if band_mhz is not None
               else None if span is None
               else (center - span / 2, center + span / 2))
    power_bg = None
    if noise is not None and band_hz is not None:
        nsp = C._norm_run_specs(noise, events=noise_events)
        _resolve_events(nsp, what="background")
        if nsp:
            try:
                # the background's own window (noise_tlim), not the signal's
                tr = band_power_trace(nsp[0]["run"], nsp[0]["ev"][0], band_hz,
                                      lo=None if lo_mhz is None else lo_mhz * 1e6,
                                      sideband=sideband,
                                      tlim=tlim if noise_tlim is None
                                      else noise_tlim,
                                      time_unit=time_unit, n_points=n_points)
                power_bg = float(np.nanmean(tr["p_w"]))
            except (FileNotFoundError, ValueError) as e:
                print(f"[fit] background in-band power: {e}")
    # the electron line: bounded to the fitted span too — far outside it the
    # spectrum barely constrains fz, and the fit finds spurious far-detuned
    # solutions (fz ~ 130 MHz with n ~ 1e6) that fit about as well
    if lo_fz is None and lo is None and span is not None:
        lo_b[2] = (center - span / 2) / 1e6
    if hi_fz is None and hi is None and span is not None:
        hi_b[2] = (center + span / 2) / 1e6
    # the tank resonance: bounded to the fitted span, started at the
    # background's (spur-free, smoothed) maximum
    if lo_f0 is None and noise_lo is None and span is not None:
        nlo[6] = (center - span / 2) / 1e6
    if hi_f0 is None and noise_hi is None and span is not None:
        nhi[6] = (center + span / 2) / 1e6
    if p0_f0 is None and noise_p0 is None and bg is not None:
        from scipy.ndimage import median_filter
        y = np.where(bg["spur"], np.nan, bg["p_dbm"])
        y = median_filter(np.nan_to_num(y, nan=np.nanmin(y)), size=9)
        np0[6] = bg["f"][int(np.argmax(y))] / 1e6
    np0 = np.clip(np0, nlo, nhi)
    if noise_params is None:
        if bg is None:
            raise ValueError("give a background run (noise=<rid>) or the "
                             "background fit itself (noise_params=[...])")
        if not quiet:
            print(f"[fit] background: {bg['n_captures']} capture(s), "
                  f"RBW {bg['rbw']/1e3:.2f} kHz — fitting "
                  f"{', '.join(U.NOISE_MODEL_PARAMS)}")
        use = ~bg["spur"]
        nf = U.fit_noise_spectrum(bg["f"][use], bg["p_dbm"][use], bg["rbw"],
                                  p0=np0,
                                  lo=nlo, hi=nhi,
                                  n_restarts=n_restarts, **model_kw)
        noise_params = nf["popt"]
        if not quiet:
            for k in nf["names"]:
                print(f"    {k:16s} {nf['params'][k]:10.4g} ± "
                      f"{nf['errors'][k]:.2g}")
            print(f"    rms residual {nf['rms']:.2f} dB")
    else:
        nf = {"names": U.NOISE_MODEL_PARAMS,
              "popt": np.asarray(noise_params, float),
              "params": dict(zip(U.NOISE_MODEL_PARAMS, noise_params))}
    noise_params = np.asarray(noise_params, float)
    out["noise"] = dict(nf, **(bg or {}))

    # ---- 2./3. windowed fits, per capture ---------------------------------- #
    for sp in specs:
        for m in sp["ev"]:
            ev = C._event_number(m["npz"])
            label = f"RID {sp['rid']} ev {ev}"
            to_s = C._unit_scale(time_unit, "us") * 1e-6
            # in-band power vs time first: its maximum is where the spectral
            # windows start (start_at_max), and the decay is fitted from it
            power, decay, t_max = None, None, None
            if band_hz is not None:
                try:
                    power = band_power_trace(sp["run"], m, band_hz,
                                             lo=lo_hz(sp["run"], lo_mhz),
                                             sideband=sideband, tlim=tlim,
                                             time_unit=time_unit,
                                             n_points=n_points)
                    power["band_hz"] = band_hz
                    decay = fit_exp_decay(
                        power["t"], power["p_w"], bg=power_bg,
                        duration=None if decay_t is None else decay_t * to_s,
                        model=decay_model)
                    if decay is not None:
                        t_max = decay["t0"]
                        if not quiet:
                            tx = ", ".join(
                                f"{k} = {decay['params'][k]/to_s:.3g} ± "
                                f"{decay['errors'][k]/to_s:.2g}"
                                for k in decay["names"] if k.startswith("tau"))
                            print(f"  in-band power, {decay_model} exp. decay "
                                  f"from {decay['t0']/to_s:.3g} to "
                                  f"{decay['t1']/to_s:.3g} {time_unit}: {tx} "
                                  f"{time_unit} (chi²/dof "
                                  f"{decay['chi2_red']:.2f})")
                except (FileNotFoundError, ValueError, MemoryError) as e:
                    print(f"[fit] {label} in-band power: {e}")
            wlim = tlim
            if start_at_max and t_max is not None:
                # the rise before the maximum is the loading transient: a
                # window straddling it is not one steady spectrum
                wlim = (t_max / to_s,
                        tlim[1] if tlim is not None else
                        _capture_nsamples(sp["run"], m,
                                          _capture_fs(sp["run"], m))
                        / _capture_fs(sp["run"], m) / to_s)
                if not quiet:
                    print(f"  windows start at the power maximum, "
                          f"{t_max/to_s:.3g} {time_unit}")
            try:
                ws = windowed_spectra(sp["run"], m, t_window=t_window,
                                      n_windows=n_windows, t_hop=t_hop,
                                      tlim=wlim, time_unit=time_unit,
                                      lo_mhz=lo_mhz, rbw_khz=rbw_khz,
                                      sideband=sideband, window=window)
            except (FileNotFoundError, ValueError) as e:
                print(f"[fit] {label}: {e}")
                continue
            k = (np.ones(len(ws["f"]), bool) if span is None
                 else np.abs(ws["f"] - center) <= span / 2)
            f, P = ws["f"][k], counts2_to_dbm(ws["P"][:, k])
            nw = len(P)
            # fit only off the background's spurs (fixed-frequency tones the
            # circuit model has no term for)
            use = np.ones(len(f), bool)
            if bg is not None and bg["spur"].any():
                df = np.median(np.diff(f))
                for fc in bg["f"][bg["spur"]]:
                    use &= np.abs(f - fc) > 0.6 * df
            # SNR: how far the window rises above the background, as the
            # largest excess [dB] of the window over the background after
            # a ~1 MHz running median (which takes the ~1 dB per-bin scatter
            # down to ~0.2 dB). A window under snr_db is the background
            # itself: its fit would be decided by the background model's
            # last fraction of a dB, not by electrons — it is not fitted.
            from scipy.ndimage import median_filter
            bgi = (np.interp(f, bg["f"], bg["p_dbm"]) if bg is not None
                   else U.hot_electron_noise_dbm(f, *noise_params,
                                                 rbw=ws["rbw"], **model_kw))
            df = np.median(np.diff(f))
            size = max(3, int(round(1e6 / df)) | 1)
            snr = np.array([np.max(median_filter((P[i] - bgi)[use], size=size,
                                                 mode="nearest"))
                            for i in range(nw)])
            has_signal = snr >= snr_db
            if not quiet and (~has_signal).any():
                print(f"  {(~has_signal).sum()} of {nw} window(s) below "
                      f"SNR {snr_db:g} dB — not fitted")
            if not quiet:
                hop = np.diff(ws["t_start"]).mean() if nw > 1 else np.nan
                print(f"[fit] {label}: {nw} windows of "
                      f"{ws['t_window']*1e3:.3f} ms, hop {hop*1e3:.3f} ms "
                      f"(overlap {100*max(0, 1 - hop/ws['t_window']):.0f} %), "
                      f"RBW {ws['rbw']/1e3:.2f} kHz, {len(f)} bins")
            if p0 is None and p0_fz is None:
                sp0[2] = center / 1e6
            sp0 = np.clip(sp0, lo_b, hi_b)

            def _fit_all(fixed, tag="", hi=None):
                hi0 = hi_b if hi is None else hi
                popt = np.full((nw, 4), np.nan)
                perr = np.full((nw, 4), np.nan)
                rms = np.full(nw, np.nan)
                at_bound = np.zeros((nw, 4), bool)
                n_ub = np.full(nw, hi0[0])
                # with Te held, n ~ 1/Te can outrun its bound: raise it
                grow = "Te" in fixed and ne_grow > 1 and ne_grow_max > 0
                if not quiet and fixed:
                    print(f"  {tag}fixed " + ", ".join(
                        f"{k} = {v:.4g}" for k, v in fixed.items()))
                for i in range(nw):
                    if not has_signal[i]:
                        continue
                    hi_i = hi0.copy()
                    r = None
                    for attempt in range(ne_grow_max + 1 if grow else 1):
                        try:
                            r = U.fit_signal_spectrum(
                                f[use], P[i][use], noise_params, ws["rbw"],
                                p0=np.clip(sp0, lo_b, hi_i), lo=lo_b,
                                hi=hi_i, n_restarts=n_restarts,
                                fixed=fixed, **model_kw)
                        except (RuntimeError, ValueError) as e:
                            print(f"    window {i}: fit failed ({e})")
                            r = None
                            break
                        n_top = (r["at_bound"][0] and r["popt"][0]
                                 > 0.5 * (lo_b[0] + hi_i[0]))
                        if not (grow and n_top and not r["at_bound"][3]
                                and attempt < ne_grow_max):
                            break
                        hi_i[0] *= ne_grow
                        if not quiet:
                            print(f"    window {i}: n on its bound — "
                                  f"refitting with n <= {hi_i[0]:.3g}")
                    if r is None:
                        continue
                    n_ub[i] = hi_i[0]
                    popt[i], perr[i], rms[i] = r["popt"], r["perr"], r["rms"]
                    at_bound[i] = r["at_bound"]
                    if not quiet:
                        print(f"    t = {ws['t_start'][i]*1e3:8.3f} ms   "
                              f"n {popt[i,0]:9.4g}  Te {popt[i,1]:7.1f} K  "
                              f"fz {popt[i,2]:8.4f} MHz  Qe {popt[i,3]:7.2f}  "
                              f"rms {rms[i]:.2f} dB"
                              + ("  [at bound]" if at_bound[i].any() else ""))
                ok = (np.isfinite(rms) & ~at_bound.any(1)
                      & np.isfinite(perr).all(1))
                return popt, perr, rms, at_bound, ok, n_ub

            n_first, i_ref, hi2 = None, None, None
            if fix == "Te":
                fixed = {"Te": Te_ub}
            elif fix == "n" and n_fixed is not None:
                fixed = {"n": float(n_fixed)}
            elif fix in ("n", None):
                # pass 1: Te held at its upper bound, which gives the
                # largest n each window can need
                popt1, _, _, bound1, _, _ = _fit_all({"Te": Te_ub},
                                                     "pass 1: ")
                n_first = popt1[:, 0]
                # windows with a real line: neither n nor Qe run to a bound
                good = np.isfinite(n_first) & ~(bound1[:, 0] | bound1[:, 3])
                if not good.any():
                    print(f"[fit] {label}: no window has a line to fit at "
                          f"Te = {Te_ub:g} K — skipped")
                    continue
                i_ref = int(np.flatnonzero(good)[np.argmax(n_first[good])])
                n_max = float(n_first[i_ref])
                if fix == "n":
                    fixed = {"n": n_max}
                else:
                    # pass 2: everything free, with n bounded by that max
                    fixed = {}
                    hi2 = hi_b.copy()
                    hi2[0] = max(n_max, lo_b[0] * 1.01)
                    if not quiet:
                        print(f"  pass 2: n <= {hi2[0]:.4g} (largest n at "
                              f"Te = {Te_ub:g} K), Te <= {Te_ub:g} K")
            else:                                   # fix == "free"
                fixed = {}
            popt, perr, rms, at_bound, ok, n_ub = _fit_all(
                fixed, "pass 2: " if n_first is not None else "", hi=hi2)
            if i_ref is not None:
                # the window that defined n_max sits at n_max and
                # Te_upperbound by construction: that is the answer there,
                # not a failed fit
                at_bound[i_ref, :2] = False
                ok[i_ref] = (np.isfinite(rms[i_ref])
                             and not at_bound[i_ref].any()
                             and np.isfinite(perr[i_ref]).all())
            if fix in ("n", None):
                low = at_bound[:, 1] & (popt[:, 1] <= lo_b[1] * 1.001)
                if low.any():
                    print(f"[fit] {label}: Te hit its lower bound "
                          f"lo_Te = {lo_b[1]:g} K in {low.sum()} window(s) — "
                          f"Te spans the range n would have, so lower lo_Te "
                          f"if that window still shows a line (an empty "
                          f"window pins Te low regardless)")
            cap = {"rid": sp["rid"], "event": ev, "label": label,
                   "t_start": ws["t_start"], "t_center": ws["t_center"],
                   "t_window": ws["t_window"],
                   "n": popt[:, 0], "n_err": perr[:, 0],
                   "Te": popt[:, 1], "Te_err": perr[:, 1],
                   "fz_MHz": popt[:, 2], "fz_err": perr[:, 2],
                   "Qe": popt[:, 3], "Qe_err": perr[:, 3],
                   "rms": rms, "ok": ok, "at_bound": at_bound,
                   "popt": popt, "perr": perr, "fixed": fixed,
                   "n_at_Te_upperbound": n_first, "n_upperbound": n_ub,
                   "f": f, "P_dbm": P, "rbw": ws["rbw"], "fit_mask": use,
                   "snr_db": snr, "has_signal": has_signal,
                   # n run down to its lower bound: the fit found no electrons
                   "no_line": (at_bound[:, 3] | (at_bound[:, 0] & (popt[:, 0]
                               < 0.5 * (lo_b[0] + hi_b[0])))),
                   "power": power, "power_bg_w": power_bg, "decay": decay,
                   "fig": None, "axes": None}
            if plot:
                cap["fig"], cap["axes"] = _plot_circuit_fit(
                    cap, out["noise"], noise_params, model_kw, time_unit,
                    drop_bounded, n_show, big_font, lw, figsize, snr_db)
                out["figs"].append(cap["fig"])
            out["captures"].append(cap)

    if len(out["captures"]) == 1:
        out.update({k: out["captures"][0][k] for k in _FIT_KEYS})
    if save and plot:
        d_out = os.path.expanduser(str(save))
        os.makedirs(d_out, exist_ok=True)
        tag = prefix or _tag(rid)
        for cap in out["captures"]:
            path = os.path.join(d_out, f"circuit_fit_{tag}_ev{cap['event']}.png")
            cap["fig"].savefig(path, dpi=dpi)
            out["saved"].append(path)
            if not quiet:
                print(f"saved {path}")
    return out


def te_profile(rid, noise=None, noise_params=None, events=None,
               Te_grid=(100, 300, 1000, 3000, 1e4, 3e4, 1e5), Te_max=3000,
               delta_chi2=4.0, n_min_line=1e3, time_unit="ms", plot=True,
               big_font=True,
               lw=1.2, quiet=True, **fit_kw):
    """How much do the spectra say about Te, and what does the choice of Te
    do to n? Every window of :func:`fit_circuit_model` is refitted with Te
    held at each value of ``Te_grid`` [K], and the fit quality is compared.

    What it shows, in the Wineland–Dehmelt circuit model: the excess power
    fixes (to first order) the product n·Te, and Te on its own enters only
    through the LINE SHAPE — a low Te needs many electrons, and many electrons
    load the tank (damping rate ∝ n), pulling and reshaping the line. So the
    data set a LOWER bound on Te (equivalently an upper bound on n) and are
    blind above it, where only n·Te is measured. An upper bound has to come
    from the physics: electrons hotter than the trap depth along the detected
    axis escape, so ``Te_max`` (default 3000 K) is the trap depth.

    Per window: ``chi2 = N_eff·rms²/rms_min²`` over the grid (``N_eff`` = the
    fitted bins / the window's ENBW, 1.5 for hann, since neighbouring bins are
    correlated), and ``Te_min`` = the lowest Te with
    ``Δchi2 <= delta_chi2`` (4 = 2σ), interpolated in log Te. Then n is
    bracketed (windows with fewer than ``n_min_line`` electrons at Te_max are
    left out): ``n_at_Te_max`` (a lower bound on n, if Te <= Te_max) to
    ``n_at_Te_min`` (the upper bound the data allow). A window where
    ``Te_min > Te_max`` is in TENSION: no physically allowed Te fits it —
    either the cloud there is not a thermal one inside the trap (e.g. still
    evaporating), or the model's absolute Te scale is off. Note that scale:
    the electron noise is calibrated only against the tank's Johnson noise at
    the assumed ``Tr`` (``model_kw``; default 10 K), so every Te here is really
    Te·(10 K / Tr).

    ``fit_kw`` goes to :func:`fit_circuit_model` (``t_window``, ``n_windows``,
    ``tlim``, ``rbw_khz``, ``span_mhz``, ``snr_db``, ...); n is fitted with
    bounds [1, 1e10] unless given. Returns ``{"Te_grid", "noise_params",
    "captures": [{"label", "t_start" [s], "rms", "dchi2", "n", "fz_MHz",
    "Qe" (each len(Te_grid) × n_windows), "Te_min", "Te_min_is_limit",
    "n_at_Te_min", "n_at_Te_max", "tension", "fig"}]}``."""
    import matplotlib.pyplot as plt
    Te_grid = np.sort(np.asarray(Te_grid, float))
    fit_kw = dict(fit_kw)
    fit_kw.setdefault("lo_n", 1.0)
    fit_kw.setdefault("ne_upperbound", 1e10)
    fit_kw.setdefault("time_unit", time_unit)
    outs = []
    for j, Te in enumerate(Te_grid):
        o = fit_circuit_model(rid, noise=noise, noise_params=noise_params,
                              events=events, fix="Te", Te_upperbound=Te,
                              plot=False, quiet=quiet, **fit_kw)
        if noise_params is None:          # fit the background once
            noise_params = o["noise"]["popt"]
        outs.append(o)
        if True:
            print(f"[te_profile] Te = {Te:g} K done "
                  f"({j + 1}/{len(Te_grid)})", flush=True)
    enbw = _ENBW.get(str(fit_kw.get("window", "hann")).lower(), 1.5)
    lg = np.log10(Te_grid)
    res = {"Te_grid": Te_grid, "noise_params": noise_params, "captures": []}
    for c, cap0 in enumerate(outs[0]["captures"]):
        caps = [o["captures"][c] for o in outs]
        rms = np.array([cp["rms"] for cp in caps])           # nT × nw
        n = np.array([cp["n"] for cp in caps])
        # a window whose fit at the Te nearest Te_max finds no line, or fewer
        # than n_min_line electrons, says nothing about Te (n's lower bound is
        # relaxed here, so "n on its bound" cannot flag it)
        jref = int(np.argmin(np.abs(np.log10(Te_grid) - np.log10(
            Te_max if Te_max is not None else Te_grid[-1]))))
        dead = caps[jref]["no_line"] | ~(caps[jref]["n"] >= n_min_line)
        rms[:, dead] = np.nan
        n[:, dead] = np.nan
        nw = rms.shape[1]
        n_eff = cap0["fit_mask"].sum() / enbw
        rmin = np.nanmin(rms, 0)
        chi2 = n_eff * rms ** 2 / rmin ** 2
        dchi2 = chi2 - np.nanmin(chi2, 0)
        Te_min = np.full(nw, np.nan)
        is_lim = np.zeros(nw, bool)
        n_lo = np.full(nw, np.nan)       # n at Te_max
        n_hi = np.full(nw, np.nan)       # n at Te_min
        for i in range(nw):
            d = dchi2[:, i]
            if not np.isfinite(d).any():
                continue
            ok = np.flatnonzero(np.isfinite(d) & (d <= delta_chi2))
            j = int(ok[0])
            if j == 0:                    # allowed down to the grid's bottom
                Te_min[i], is_lim[i] = Te_grid[0], True
            else:                         # interpolate where d crosses
                d0, d1 = d[j - 1], d[j]
                x = (d0 - delta_chi2) / (d0 - d1) if d0 != d1 else 1.0
                Te_min[i] = 10 ** (lg[j - 1] + x * (lg[j] - lg[j - 1]))
            good = np.isfinite(n[:, i]) & (n[:, i] > 0)
            if good.sum() >= 2:
                ln = np.log10(n[good, i])
                n_hi[i] = 10 ** np.interp(np.log10(Te_min[i]), lg[good], ln)
                if Te_max is not None:
                    n_lo[i] = 10 ** np.interp(np.log10(Te_max), lg[good], ln)
        tension = (np.isfinite(Te_min) & (Te_min > Te_max) if Te_max is not None
                   else np.zeros(nw, bool))
        cr = {"label": cap0["label"], "t_start": cap0["t_start"], "rms": rms,
              "dchi2": dchi2, "n": n,
              "fz_MHz": np.array([cp["fz_MHz"] for cp in caps]),
              "Qe": np.array([cp["Qe"] for cp in caps]),
              "Te_min": Te_min, "Te_min_is_limit": is_lim,
              "n_at_Te_min": n_hi, "n_at_Te_max": n_lo, "tension": tension,
              "fig": None}
        if plot:
            cr["fig"] = _plot_te_profile(cr, Te_grid, Te_max, delta_chi2,
                                         time_unit, big_font, lw)
        res["captures"].append(cr)
    return res


def _plot_te_profile(cr, Te_grid, Te_max, delta_chi2, time_unit, big_font,
                     lw):
    import matplotlib.pyplot as plt
    s_to = 1e6 * C._unit_scale("us", time_unit)
    t = cr["t_start"] * s_to
    have = np.isfinite(cr["Te_min"])
    with C._rc(big_font=big_font):
        fig, ax = plt.subplots(1, 3, constrained_layout=True, figsize=(17, 5))
        a = ax[0]
        idx = np.flatnonzero(have)
        cols = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, max(1, len(idx))))
        for col, i in zip(cols, idx):
            a.plot(Te_grid, cr["dchi2"][:, i], "o-", color=col, lw=lw, ms=4)
        a.axhline(delta_chi2, color="tab:red", ls="--", lw=lw,
                  label=rf"$\Delta\chi^2$ = {delta_chi2:g}")
        if Te_max is not None:
            a.axvline(Te_max, color="k", ls=":", lw=lw,
                      label=f"$T_{{e,max}}$ = {Te_max:g} K")
        a.set_yscale("symlog", linthresh=1)
        a.set_ylim(bottom=0)
        a.set(xscale="log", xlabel="Fixed $T_e$ (K)",
              ylabel=r"$\Delta\chi^2$ of the window fit",
              title="each window, early (light) to late (dark)")
        a.legend(fontsize="small")

        a = ax[1]
        lim = cr["Te_min_is_limit"]
        a.plot(t[have & ~lim], cr["Te_min"][have & ~lim], "o--", color="C0",
               lw=lw, ms=5, label=r"lowest $T_e$ allowed (2$\sigma$)")
        if (have & lim).any():
            a.plot(t[have & lim], cr["Te_min"][have & lim], "v", color="C0",
                   ms=7, mfc="none", label="below the grid")
        if Te_max is not None:
            a.axhline(Te_max, color="tab:red", ls="--", lw=lw * 1.5,
                      label=f"trap-depth limit {Te_max:g} K")
            if cr["tension"].any():
                a.plot(t[cr["tension"]], cr["Te_min"][cr["tension"]], "o",
                       ms=11, mfc="none", mec="tab:red", mew=1.5,
                       label=r"tension: $T_{e,min} > T_{e,max}$")
        a.set(yscale="log", xlabel=f"FFT window start ({time_unit})",
              ylabel="$T_e$ (K)", title="what the spectra allow")
        a.legend(fontsize="small")

        a = ax[2]
        ok = have & np.isfinite(cr["n_at_Te_max"])
        hi = np.where(cr["tension"], np.nan, cr["n_at_Te_min"])
        a.fill_between(t[ok], cr["n_at_Te_max"][ok], hi[ok], color="C0",
                       alpha=0.3, lw=0, label=r"$T_{e,min} \leq T_e \leq T_{e,max}$")
        a.plot(t[ok], cr["n_at_Te_max"][ok], "-", color="C0", lw=lw * 1.5,
               label=f"n at $T_e$ = {Te_max:g} K (lower bound)")
        a.plot(t[ok], hi[ok], "--", color="C0", lw=lw,
               label=r"n at $T_{e,min}$ (upper bound)")
        if cr["tension"].any():
            a.plot(t[ok & cr["tension"]], cr["n_at_Te_max"][ok & cr["tension"]],
                   "o", ms=9, mfc="none", mec="tab:red", mew=1.5,
                   label="tension: no allowed $T_e$ fits")
        a.set(yscale="log", xlabel=f"FFT window start ({time_unit})",
              ylabel="Electron number $n$", title="n allowed")
        a.legend(fontsize="small")
        for a in ax:
            a.grid(True, which="both", alpha=0.4)
        fig.suptitle(cr["label"], fontsize="small")
    return fig


def _sci_pm(v, err, sig=2):
    """``(v ± err) × 10^k`` as mathtext, both on v's power of ten"""
    if not np.isfinite(v) or v == 0:
        return f"{v:g}"
    k = int(np.floor(np.log10(abs(v))))
    e = f" \\pm {err / 10**k:.{sig}f}" if np.isfinite(err) else ""
    return rf"$({v / 10**k:.{sig}f}{e}) \times 10^{{{k}}}$"


def _decay_label(dc, s_to, time_unit):
    """legend text of a decay fit: its time constant(s) with errors"""
    sub = {"tau": "", "tau1": "_1", "tau2": "_2"}
    parts = [rf"$\tau{sub[k]}$ = {dc['params'][k]*s_to:.3g} ± "
             rf"{dc['errors'][k]*s_to:.2g}"
             for k in dc["names"] if k.startswith("tau")]
    kind = "double-exp." if dc["model"] == "double" else "exp."
    return f"{kind} fit, " + ", ".join(parts) + f" {time_unit}"


def _plot_circuit_fit(cap, bg, noise_params, model_kw, time_unit,
                      drop_bounded, n_show, big_font, lw, figsize, snr_db=None):
    """the 2×2 summary of one capture's windowed fit: spectra + fits, Qe & fz
    vs window start time, the in-band power vs time with its exponential
    decay fit, and n vs window start time."""
    import matplotlib.pyplot as plt
    import edes.modules.detection.detection_utils as U
    s_to = 1e6 * C._unit_scale("us", time_unit)
    fitted = np.isfinite(cap["n"])
    keep = (fitted[:, None] & ~cap["at_bound"] if drop_bounded
            else np.repeat(fitted[:, None], 4, 1))     # per parameter
    # a window without a line (Qe on its bound, or n down at its lower one):
    # none of its parameters mean anything
    keep &= ~cap.get("no_line", np.zeros(len(fitted), bool))[:, None]
    # fz means nothing once the line itself is gone (Qe run to its bound)
    keep[:, 2] &= keep[:, 3]
    # a window with a line, but with THIS parameter on a bound, is still drawn
    # — hollow and without an error bar — so a pinned Te reads as pinned
    # instead of vanishing; a window with no line at all is left out
    line = keep[:, 3]
    if drop_bounded:
        # an error bar larger than the value says the fit did not determine
        # it: drawn hollow like a bound, and kept out of the y range
        undet = cap["perr"] > np.abs(cap["popt"])
        keep &= ~undet
        keep[:, 3] &= line
    hollow = (line[:, None] & ~keep) if drop_bounded else np.zeros_like(keep)
    ok = cap["ok"] if drop_bounded else fitted
    t = cap["t_start"] * s_to
    with C._rc(big_font=big_font):
        fig, ax = plt.subplots(2, 2, constrained_layout=True,
                               figsize=figsize or (15, 9))
        a = ax[0, 0]
        if bg is not None and "p_dbm" in bg:
            a.plot(bg["f"] / 1e6, bg["p_dbm"], color=NOISE_COLOR,
                   ls=(0, (5, 2.5)), lw=lw * 1.6, zorder=1.8,
                   label="background")
            a.plot(bg["f"] / 1e6,
                   U.hot_electron_noise_dbm(bg["f"], *noise_params,
                                            rbw=bg["rbw"], **model_kw),
                   color="0.45", lw=lw * 1.6, zorder=1.9)
        idx = np.flatnonzero(keep[:, 3] if keep[:, 3].any() else fitted)
        if len(idx) and n_show:
            pick = idx[np.unique(np.linspace(0, len(idx) - 1,
                                             min(n_show, len(idx))).astype(int))]
            cols = [f"C{k % 10}" for k in range(len(pick))]
            for i, col in zip(pick, cols):
                a.plot(cap["f"] / 1e6, cap["P_dbm"][i], color=col, lw=lw * 0.7,
                       alpha=0.5, zorder=2.2)
                a.plot(cap["f"] / 1e6,
                       U.hot_electron_signal_dbm(cap["f"], *cap["popt"][i],
                                                 *noise_params, rbw=cap["rbw"],
                                                 **model_kw),
                       color=col, lw=lw * 1.8, zorder=2.5,
                       label=f"t = {t[i]:.3g} {time_unit}")
        a.set(xlabel="Frequency (MHz)", ylabel="Power spectrum (dBm)",
              title=f"{cap['label']} — {cap['t_window']*s_to:.3g} {time_unit} "
                    f"windows, RBW {cap['rbw']/1e3:.2f} kHz")
        a.legend(fontsize="small")

        def _pts(a, j, key, color, label=None, scale=1.0):
            """filled points with error bars where the parameter is free of
            its bounds, hollow ones where it sits on one, one dashed line
            through both"""
            y = cap[key] / scale
            both = keep[:, j] | hollow[:, j]
            a.plot(t[both], y[both], "--", color=color, lw=lw, zorder=2)
            k = keep[:, j]
            err = cap[{"fz_MHz": "fz_err"}.get(key, key + "_err")] / scale
            a.errorbar(t[k], y[k], err[k], fmt="o", ms=5,
                       color=color, capsize=2, lw=lw, label=label, zorder=3)
            h = hollow[:, j]
            if h.any():
                a.plot(t[h], y[h], "o", ms=6, mfc="none", mew=1.5,
                       color=color, zorder=3,
                       label=None if label is None else f"{label} (on bound)")

        a = ax[0, 1]
        _pts(a, 3, "Qe", "C0", "$Q_e$")
        a.set(xlabel=f"FFT window start ({time_unit})",
              ylabel="Electron quality factor $Q_e$")
        a2 = a.twinx()
        _pts(a2, 2, "fz_MHz", "tab:red", "$f_z$")
        a2.set_ylabel("Resonance frequency $f_z$ (MHz)")
        a2.grid(False)
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, loc="best")

        a = ax[1, 0]
        pw = cap.get("power")
        if pw is not None:
            a.plot(pw["t"] * s_to, pw["p_w"] * 1e9, color="C0", lw=lw,
                   zorder=2.5, label="signal")
            if cap.get("power_bg_w") is not None:
                a.axhline(cap["power_bg_w"] * 1e9, color=NOISE_COLOR,
                          ls=(0, (5, 2.5)), lw=lw * 1.6, zorder=1.8,
                          label="background")
            dc = cap.get("decay")
            if dc is not None:
                tt = np.linspace(dc["t0"], dc["t1"], 400)
                a.plot(tt * s_to, decay_curve(dc, tt) * 1e9, color="tab:red",
                       lw=lw * 1.8, zorder=3, label=_decay_label(dc, s_to,
                                                                 time_unit))
            b1, b2 = pw["band_hz"]
            a.set_title(f"in-band power, {b1/1e6:.4g}–{b2/1e6:.4g} MHz",
                        fontsize="small")
            a.legend(fontsize="small")
        else:
            a.text(0.5, 0.5, "no in-band power trace", transform=a.transAxes,
                   ha="center", va="center", color="0.4")
        a.set(xlabel=f"Time ({time_unit})", ylabel="In-band power (nW)")
        # the power of ten goes into the axis label, not a floating offset
        shown = keep[:, 0] | hollow[:, 0]
        nmax = np.nanmax(np.abs(cap["n"][shown])) if shown.any() else 1.0
        e10 = int(np.floor(np.log10(nmax))) if nmax > 0 else 0
        _pts(ax[1, 1], 0, "n", "C0", scale=10.0 ** e10)
        te_fix = (cap.get("fixed") or {}).get("Te")
        ax[1, 1].set(xlabel=f"FFT window start ({time_unit})",
                     ylabel=rf"Electron number $n$ ($\times 10^{{{e10}}}$)")
        if te_fix is not None:
            ax[1, 1].set_title(f"at $T_e$ = {te_fix:g} K (n is a lower bound "
                               f"if $T_e \\leq$ {te_fix:g} K)",
                               fontsize="small")
        # the largest and smallest well-determined n, labelled
        k = np.flatnonzero(keep[:, 0])
        if len(k):
            n, ne = cap["n"], cap["n_err"]
            lines = []
            for i, word in ((k[np.argmax(n[k])], "max"),
                            (k[np.argmin(n[k])], "min")):
                ax[1, 1].plot(t[i], n[i] / 10.0 ** e10, "o", ms=11, mfc="none",
                              mec="tab:red", mew=1.6, zorder=4)
                lines.append(f"{word} $n$ = {_sci_pm(n[i], ne[i])}")
            # in the empty upper right of a decaying n, clear of the points
            ax[1, 1].text(0.97, 0.95, "\n".join(lines), ha="right", va="top",
                          transform=ax[1, 1].transAxes, fontsize="small",
                          color="tab:red",
                          bbox=dict(boxstyle="round", fc="white", ec="0.8"))
        for a, name in ((ax[1, 1], "n"),):
            if name in (cap.get("fixed") or {}):
                a.set_title(f"{name} fixed at {cap['fixed'][name]:.4g}",
                            fontsize="small")
        for a, j in ((ax[1, 1], 0),):
            if not (keep[:, j] | hollow[:, j]).any():
                a.text(0.5, 0.5, "no window with a line\n(see the arrays)",
                       transform=a.transAxes, ha="center", va="center",
                       color="0.4")
        for a in ax.flat:
            a.grid(True)
        if drop_bounded and (~keep).any():
            parts = [f"{nm} {hollow[:, j].sum()}/{len(t)}"
                     for nm, j in (("n", 0), ("$f_z$", 2), ("$Q_e$", 3))
                     if hollow[:, j].any()]
            msg = []
            if parts:
                msg.append("on a fit bound (hollow): " + ", ".join(parts))
            low = ~cap.get("has_signal", np.ones(len(t), bool))
            if low.any() and snr_db is not None:
                msg.append(f"below SNR {snr_db:g} dB, not fitted: "
                           f"{low.sum()}/{len(t)}")
            if (~line & ~low).any():
                msg.append(f"no line, not shown: {(~line & ~low).sum()}"
                           f"/{len(t)}")
            msg.append("hollow = on a bound or error > value")
            fig.suptitle(";   ".join(msg), fontsize="small")
    return fig, ax


# --------------------------------------------------------------------------- #
#  command line:  python rfsoc_spectrum.py <rid> [...]
# --------------------------------------------------------------------------- #
_EXAMPLES = """\
examples:
  # RF spectrum of every capture in run 11345, 10 kHz RBW, 4 MHz span
  python rfsoc_spectrum.py 11345 --rbw 10 --span 4

  # ... plus the band-filtered |v(t)| for 175.3-175.5 MHz
  python rfsoc_spectrum.py 11345 --rbw 10 --span 4 --band 175.3 175.5

  # one event of two runs, with a noise run as the grey background spectrum
  python rfsoc_spectrum.py 11344 11345 --noise 11338 --events 1 \\
      --span 6 --band 175.3 175.5 --outdir ~/plots

  # full spectrum plus a 200 kHz close-up around 175.4 MHz
  python rfsoc_spectrum.py 11345 --zoom 175.4 --zoom-width 200

  # zoom the analysis onto 16.0-16.5 ms of the capture, show instead of save
  python rfsoc_spectrum.py 11345 --tlim 16.0 16.5 --time-unit ms --rbw 2 \\
      --span 1 --show
"""


def _rid(s):
    """an RID if it looks like one, else a path to the results .h5"""
    return int(s) if str(s).isdigit() else s


def _evlist(s):
    """``--events 1 3-5 8`` -> [1, 3, 4, 5, 8]; also accepts ``1,2``"""
    out = []
    for part in str(s).replace(",", " ").split():
        if "-" in part.strip("-"):
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _parse_args(argv=None):
    import argparse
    p = argparse.ArgumentParser(
        prog="rfsoc_spectrum.py", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="RF spectrum of the RFSoC DDR4 I/Q captures, and the "
                    "band-filtered magnitude back in the time domain.",
        epilog=_EXAMPLES)
    p.add_argument("rid", nargs="+", type=_rid,
                   help="RID(s) or path(s) to the results .h5")
    p.add_argument("--events", nargs="+", type=_evlist, default=None,
                   help="capture numbers to plot, e.g. --events 1 3-5 "
                        "(default: every capture in the run)")
    p.add_argument("--noise", nargs="+", type=_rid, default=None,
                   help="RID(s) for the background spectrum — averaged over all "
                        "their captures into one black dashed trace")
    p.add_argument("--noise-events", nargs="+", type=_evlist, default=None,
                   help="restrict which captures of the noise run(s) are averaged")
    p.add_argument("--noise-stat", default="mean", choices=("mean", "median"),
                   help="how the background captures are combined (default: mean)")
    p.add_argument("--no-noise-average", action="store_true",
                   help="draw every background capture instead of their average")

    g = p.add_argument_group("frequency")
    g.add_argument("--lo", type=float, default=None, metavar="MHz",
                   help="down-conversion LO (default: the run's read_freq, "
                        f"else {LO_MHZ_DEFAULT} MHz)")
    g.add_argument("--rbw", type=float, default=10.0, metavar="kHz",
                   help="resolution bandwidth (default: 10)")
    g.add_argument("--span", type=float, default=None, metavar="MHz",
                   help="plotted span (default: the whole sample rate)")
    g.add_argument("--center", type=float, default=None, metavar="MHz",
                   help="centre of the span (default: the LO)")
    g.add_argument("--zoom", nargs="+", type=float, default=None, metavar="MHz",
                   help="add a close-up of the spectrum around each of these "
                        "RF frequencies")
    g.add_argument("--zoom-width", nargs="+", type=float, default=None,
                   metavar="kHz", help="width of the close-up(s), one for all "
                                       "or one each (default: 40 x RBW)")
    g.add_argument("--zoom-inset", action="store_true",
                   help="draw the close-ups inside the spectrum axes")
    g.add_argument("--window", default="hann", help="FFT window (default: hann)")
    g.add_argument("--sideband", type=int, choices=(1, -1), default=-1,
                   help="-1: f_RF = LO - f_baseband, the conjugated DDC "
                        "the readout uses (default); +1 mirrors it")
    g.add_argument("--dbm-offset", type=float, default=None, metavar="dB",
                   help="dB added to 10*log10(counts^2) to get dBm "
                        "(default: the module's DBM_CAL_DB)")
    g.add_argument("--no-dbm", action="store_true",
                   help="label the axis 'dB re 1 count' instead of dBm")

    g = p.add_argument_group("band filter (the second figure)")
    g.add_argument("--band", nargs=2, type=float, default=None,
                   metavar=("F1", "F2"),
                   help="RF band to keep, in MHz — without it only the "
                        "spectrum is produced")
    g.add_argument("--taper", type=float, default=0.05, metavar="FRAC",
                   help="raised-cosine band-edge width, as a fraction of the "
                        "bandwidth (default: 0.05)")
    g.add_argument("--n-points", type=int, default=4000,
                   help="display points per trace (default: 4000)")
    g.add_argument("--decimation", type=int, default=None,
                   help="fixed samples per display bin (overrides --n-points)")
    g.add_argument("--db", action="store_true",
                   help="plot 20*log10|v| instead of counts")
    g.add_argument("--no-envelope", action="store_true",
                   help="hide the min-max envelope, draw only the decimated "
                        "mean curve")
    g.add_argument("--autoscale", action="store_true",
                   help="scale each time-domain panel's y axis to its mean "
                        "curve, not the min-max envelope")
    g.add_argument("--power", action="store_true",
                   help="plot the in-band power |v|^2 instead of |v| "
                        "(with --db: 10*log10|v|^2 in dBm)")
    g.add_argument("--raw", action="store_true",
                   help="also draw the unfiltered |I,Q| on a twin right axis")
    g.add_argument("--no-split", action="store_true",
                   help="overlay the captures on one axes instead of one panel each")

    g = p.add_argument_group("window / output")
    g.add_argument("--tlim", nargs="+", type=float, default=None,
                   metavar="T",
                   help="analyse only this slice of the capture (in "
                        "--time-unit). Give several PAIRS -- T0 T1 T2 T3 ... -- "
                        "to use several disjoint windows; their segments are "
                        "pooled into one spectrum")
    g.add_argument("--time-unit", default="ms", choices=("ns", "us", "ms", "s"),
                   help="unit for --tlim and the time axis (default: ms)")
    g.add_argument("--outdir", default=".", help="where to save the PNGs (default: .)")
    g.add_argument("--prefix", default=None, help="file name prefix (default: from the RIDs)")
    g.add_argument("--dpi", type=int, default=150)
    g.add_argument("--show", action="store_true", help="open the figures instead of only saving")
    g.add_argument("--no-save", action="store_true", help="do not write PNGs")
    g.add_argument("--no-big-font", action="store_true",
                   help="use the compact module style instead of big_plt_font")
    return p.parse_args(argv)


def main(argv=None):
    """Entry point for ``python rfsoc_spectrum.py …`` — a thin wrapper around
    :func:`analyze`, which is the same thing callable from a notebook."""
    a = _parse_args(argv)
    import matplotlib
    if not a.show:
        matplotlib.use("Agg")                  # headless: only write files
    import matplotlib.pyplot as plt

    events = None if a.events is None else [e for grp in a.events for e in grp]
    out = analyze(a.rid if len(a.rid) > 1 else a.rid[0],
                  band_mhz=a.band, events=events, noise=a.noise, lo_mhz=a.lo,
                  rbw_khz=a.rbw, span_mhz=a.span, center_mhz=a.center,
                  zoom_mhz=a.zoom, zoom_khz=a.zoom_width,
                  zoom_mode="inset" if a.zoom_inset else "panel",
                  window=a.window, sideband=a.sideband, dbm_offset=a.dbm_offset,
                  dbm=not a.no_dbm,
                  tlim=_cli_tlim(a.tlim), time_unit=a.time_unit,
                  taper_frac=a.taper,
                  n_points=a.n_points, decimation=a.decimation, db=a.db,
                  band_power=a.power, band_autoscale=a.autoscale,
                  band_envelope=not a.no_envelope,
                  show_raw=a.raw, split=not a.no_split,
                  noise_average=not a.no_noise_average, noise_stat=a.noise_stat,
                  noise_events=(None if a.noise_events is None
                                else [e for g in a.noise_events for e in g]),
                  big_font=not a.no_big_font, prefix=a.prefix, dpi=a.dpi,
                  save=None if a.no_save else a.outdir)
    if out["ax_spectrum"] is None:
        return 1
    if a.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
