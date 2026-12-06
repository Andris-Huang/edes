"""
pmon_analysis.py
================

Post-processing for the parametric-drive monitor (``ParametricMonitorRFSoC``,
``qick_standby run --mode pmon``): the drive is ON the whole session (a
continuous triangle chirp around f_p_center), the ADC is read out at
f_p_center/2 every tick, and the trap-RF attenuator (-> f_secular) is cycled
V_hold -> V_dip -> V_hold by the AWG every ``atten_hold_s + period``.

Data: ``<RFSOC_DATA>/pmon_<rid>_<date>_<time>/pmon.h5`` (written by
``pmon_store.PmonStore`` on the ARTIQ host):

    tier1   one row per 10 ms block: mean |A|^2 / max |A|^2 of the tick-long
            accumulator windows at f_p_center/2 (ADC counts^2), the rolling floor,
            the attenuator tags (rep, phase, v_ctrl) and flags
    tier2   one row per 10 ms DDR4 record (every tier2_interval_s, + triggers):
            full band (dB), resonator window, complex ROI +/-roi_half around f_p/2
    atten   one row per AWG trigger edge

Quick use::

    import edes.experiments.analysis.pmon_analysis as P
    run = P.load(11827)
    P.summary(run)
    P.plot_timeline(run)
    P.plot_vs_vctrl(run)
    P.plot_tier2_band(run)
    P.plot_roi_record(run, 0)

Frequency convention: the DDC puts +RF offsets at -f in the record
(``iq_flip``), so RF = LO - f_record (``sideband = -1``, as in
:mod:`rfsoc_spectrum`); every frequency axis here is RF.
"""

import glob
import json
import os

import numpy as np
from matplotlib import pyplot as plt

from edes.modules.variable_attenuator import var_attn_utils as VA

RFSOC_DATA_ROOT = os.environ.get("RFSOC_DATA", "/home/electron/data/RFSoc_data")

FLAG_SETTLING = 1
FLAG_AFTER_GAP = 2
FLAG_TRIGGER = 4
FLAG_SWEEP = 8         # triggered mode: block overlaps a drive sweep
FLAG_CLIPPED = 16      # triggered mode: a window sum saturated
PHASE_NAMES = {0: "hold", 1: "ramp down", 2: "ramp up"}
PHASE_COLORS = {0: "0.85", 1: "tab:blue", 2: "tab:orange"}

# signal palette: tab10 without its grey (grey / black are reserved for references)
_PALETTE = [c for i, c in enumerate(plt.get_cmap("tab10").colors) if i != 7]
_LW = 1.2          # dense traces: thinner than big_plt_font's 2.5
_LW_REF = 2.5      # reference / background lines stay heavy


# --------------------------------------------------------------------------- #
#  loading
# --------------------------------------------------------------------------- #
def find_session(rid) -> str:
    """Directory of RID ``rid``'s pmon session (or pass the directory / pmon.h5 itself)."""
    if isinstance(rid, str):
        return os.path.dirname(rid) if rid.endswith(".h5") else rid
    hits = sorted(glob.glob(os.path.join(RFSOC_DATA_ROOT, f"pmon_{int(rid)}_*")))
    hits = [h for h in hits if os.path.exists(os.path.join(h, "pmon.h5"))]
    if not hits:
        raise FileNotFoundError(f"no pmon_{rid}_*/pmon.h5 under {RFSOC_DATA_ROOT}")
    return hits[-1]


def load(rid, roi=True, windows=False) -> dict:
    """Everything in a session's pmon.h5 as numpy arrays.

    Returns a dict: ``cfg`` (config), ``meta`` (first chunk's meta: tick, chirp,
    f_half), ``tier1`` / ``tier2`` / ``atten`` / ``events`` (dicts of arrays),
    ``t0`` (wall-clock start, s), ``lo_mhz`` (readout LO), ``sideband``.
    ``roi=False`` skips the complex ROI (the largest tier-2 product).

    Triggered DDR4 mode (``run["triggered"]``: the drive HOLDS at f_p_hold, the detector is
    the coherent power of every trig_win_ms window): tier-1 ``floor`` is then the board's
    WINDOW (coherent) floor; it is kept as ``tier1["w_floor"]`` and ``tier1["floor"]`` is
    replaced by a rolling median of ``p_mean`` (:func:`_rolling_floor`) so the in-band power
    plots stay "/ floor" as in periodic mode. ``windows=True`` also loads the per-window
    coherent amplitudes (``run["windows"]``: i, q, flags, + t (s since start), w_floor,
    pw = |<A>_w|^2, snr = pw / w_floor, x = pw / local mean; a 16 h run
    is ~58 M windows, ~1.5 GB in memory).
    """
    import h5py

    d = find_session(rid)
    path = os.path.join(d, "pmon.h5")
    run = {"dir": d, "h5": path, "rid": rid if not isinstance(rid, str) else None}
    with h5py.File(path, "r") as f:
        run["session_id"] = f.attrs.get("session_id", "")
        sids = f.attrs.get("session_ids")
        run["session_ids"] = json.loads(sids) if sids else [run["session_id"]]
        run["cfg"] = json.loads(f.attrs["config_json"])
        metas = [json.loads(m) for m in f["chunks/meta_json"][()]] if "chunks" in f else []
        run["chunk_meta"] = metas
        run["meta"] = metas[0] if metas else {}
        groups = ("tier1", "tier2", "atten", "events", "records") + (("windows",) if windows else ())
        for grp in groups:
            g = f.get(grp)
            run[grp] = {k: g[k][()] for k in g if roi or k != "roi"} if g is not None else {}
    if run["rid"] is None:
        try:
            run["rid"] = int(os.path.basename(d).split("_")[1])
        except (IndexError, ValueError):
            pass
    cfg, meta = run["cfg"], run["meta"]
    run["lo_mhz"] = float(meta.get("f_half_mhz", cfg["f_p_center_mhz"] / 2))
    run["sideband"] = -1 if cfg.get("iq_flip", True) else 1
    run["triggered"] = str(cfg.get("pmon_ddr4_mode", "periodic")).lower() == "triggered"
    if run["triggered"]:
        run["lo_mhz"] = float(cfg.get("f_p_hold_mhz", 2 * run["lo_mhz"])) / 2
    t1 = run["tier1"]
    if len(t1.get("floor", [])):
        fl = t1["floor"].astype(float)
        t1["floor"] = np.where(np.isfinite(fl), fl, np.nanmedian(fl)).astype(np.float32)
        if run["triggered"]:
            t1["w_floor"] = t1["floor"]
            t1["floor"] = _rolling_floor(t1["p_mean"], int(cfg.get("floor_window_blocks", 3000)))
    run["t0"] = float(t1["t"][0]) if len(t1.get("t", [])) else \
        float(run["tier2"]["t"][0]) if len(run["tier2"].get("t", [])) else 0.0
    status = os.path.join(d, "status.json")
    run["status"] = json.load(open(status)) if os.path.exists(status) else {}
    if run["status"].get("state") != "stopped" or len(run["session_ids"]) > 1:
        # a restarted run: the LAST board session's status says how the run ended
        last = os.path.join(d, run["session_ids"][-1], "status.json")
        alt = os.path.join(os.path.dirname(d), run["session_ids"][-1], "status.json")
        for sp_ in (last, alt):
            if os.path.exists(sp_):
                run["status"] = json.load(open(sp_))
                break
    if windows and run.get("windows"):
        _window_times(run)
    return run


def _rolling_floor(p, window, step=100):
    """Rolling median of ``p`` over ``window`` samples, on a ``step`` grid (median of each
    step-long chunk, then the median of the window / step chunks around it), interpolated
    back to every sample. Cheap enough for millions of blocks."""
    p = np.asarray(p, float)
    n = (p.size // step) * step
    if n < step:
        return np.full(p.size, np.nanmedian(p), np.float32)
    c = np.nanmedian(p[:n].reshape(-1, step), axis=1)
    k = max(1, window // step)
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(k // 2, np.nan), c, np.full(k - 1 - k // 2, np.nan)]
    r = np.nanmedian(sliding_window_view(pad, k), axis=1)
    x = (np.arange(c.size) + 0.5) * step
    return np.interp(np.arange(p.size), x, r).astype(np.float32)


def _window_times(run):
    """Wall time, floor and SNR of every triggered-mode window. Board sessions are found from
    the tick0 resets (each restart counts ticks from 0 again)."""
    t1, w = run["tier1"], run["windows"]
    bt, wt = t1["tick0"], w["tick0"]
    bseg = np.r_[0, np.flatnonzero(np.diff(bt) < 0) + 1, bt.size]
    wseg = np.r_[0, np.flatnonzero(np.diff(wt) < 0) + 1, wt.size]
    if len(bseg) != len(wseg):
        raise ValueError(f"{len(bseg) - 1} tier-1 vs {len(wseg) - 1} window sessions")
    tick_s = run["meta"].get("tick_s", run["cfg"]["tick_us"] * 1e-6)
    tw = np.empty(wt.size)
    fw = np.empty(wt.size, np.float32)
    for k in range(len(bseg) - 1):
        a, b, c, d = bseg[k], bseg[k + 1], wseg[k], wseg[k + 1]
        j = np.clip(np.searchsorted(bt[a:b], wt[c:d], "right") - 1, 0, b - a - 1)
        tw[c:d] = t1["t"][a:b][j] + (wt[c:d] - bt[a:b][j]) * tick_s
        fw[c:d] = t1["w_floor"][a:b][j] if "w_floor" in t1 else np.nan
    w["t"] = tw - run["t0"]           # s since the session start, like rel_t(tier1 t)
    w["w_floor"] = fw
    w["pw"] = w["i"].astype(np.float32) ** 2 + w["q"].astype(np.float32) ** 2
    w["snr"] = (w["pw"] / fw).astype(np.float32)
    del w["tick0"]                    # ~0.5 GB on a 16 h run; t replaces it
    _window_norm(run)


def _window_norm(run, bin_s=0.1):
    """``windows["x"]`` = pw / its local expected value: the mean window power of the same
    attenuator cycle (slow drifts, restarts) x the session's mean profile vs time since the
    trigger (the attenuator's own +/-15 % modulation, which the board's 30 s rolling floor
    does not follow). For noise x is exponential with mean 1: P(x > a) = exp(-a)."""
    w = run["windows"]
    ta = rel_t(run, run["atten"]["t"])
    k = (np.searchsorted(ta, w["t"], "right") - 1).astype(np.int32)
    dts = (w["t"] - ta[np.clip(k, 0, None)]).astype(np.float32)
    pw = w["pw"]
    good = (w["flags"] & (FLAG_AFTER_GAP | FLAG_CLIPPED)) == 0
    kk = k + 1                                          # 0 = before the first trigger
    nc = ta.size + 1
    cm = np.bincount(kk[good], pw[good].astype(np.float64), minlength=nc) / np.maximum(np.bincount(kk[good], minlength=nc), 1)
    period = run["cfg"]["atten_hold_s"] + run["cfg"]["atten_wave_t_s"][-1]
    edges = np.arange(0, period + 30 * bin_s, bin_s)    # + slack: a few cycles run long
    j = np.clip(np.digitize(dts, edges) - 1, 0, edges.size - 2).astype(np.int32)
    del dts
    m = good & (k >= 0)
    r = (pw / cm[kk].astype(np.float32))
    del kk
    prof = np.bincount(j[m], r[m], minlength=edges.size - 1) / np.maximum(np.bincount(j[m], minlength=edges.size - 1), 1)
    prof[prof == 0] = 1.0
    pj = prof.astype(np.float32)[j]
    pj[k < 0] = 1.0
    r /= pj
    w["x"] = r
    w["prof_t"], w["prof"] = 0.5 * (edges[1:] + edges[:-1]), prof


def rel_t(run, t):
    """Wall-clock -> seconds since the session start."""
    return np.asarray(t, float) - run["t0"]


def atten_db(run, v_ctrl):
    """ZX73 datasheet attenuation at ``v_ctrl``."""
    return VA.zx73_attn_db(np.asarray(v_ctrl, float))


def drive_offset_khz(run, tick):
    """Programmed drive f_p - f_p_center (kHz) at tProc tick(s) ``tick``: a triangle
    that starts at the top going down (same model as pmon_hw/make_figures_pmon.py)."""
    ch = run["meta"]["chirp"]
    n, span = ch["n_half"], ch["span_khz"]
    k = (np.asarray(tick, float) - 1) % (2 * n)
    return np.where(k < n, span / 2 - k * span / n, -span / 2 + (k - n) * span / n)


def _rf_mhz(run, f_rec_hz):
    """Record (baseband) frequency -> RF (MHz)."""
    return run["lo_mhz"] + run["sideband"] * np.asarray(f_rec_hz, float) / 1e6


def _db(p):
    return 10 * np.log10(np.maximum(np.asarray(p, float), 1e-30))


def summary(run) -> None:
    cfg, t1, t2, at = run["cfg"], run["tier1"], run["tier2"], run["atten"]
    nb, nr = len(t1.get("t", [])), len(t2.get("t", []))
    dur = (t1["t"][-1] - t1["t"][0] + cfg["t_blk_ms"] * 1e-3) if nb else 0.0
    fl = t1.get("flags", np.zeros(0, np.uint8))
    wave_v = np.asarray(cfg.get("atten_wave_V", []), float)
    print(f"RID {run['rid']}  session {run['session_id']}"
          + (f"  ({len(run['session_ids'])} board sessions)" if len(run["session_ids"]) > 1 else ""))
    print(f"  {run['h5']}")
    t_end = max([rel_t(run, g["t"][-1]) for g in (t1, t2) if len(g.get("t", []))] + [dur])
    print(f"  duration {t_end:.1f} s = {t_end / 60:.2f} min   state: {run['status'].get('state', '?')}"
          + (f"   last error: {run['status']['last_error']}" if run["status"].get("last_error") else ""))
    if nb and t_end - dur > 60:
        print(f"  !! tier 1 stops at {dur:.1f} s ({dur / 60:.1f} min); tier 2 continues to {t_end:.1f} s")
    if run.get("triggered"):
        print(f"  TRIGGERED mode: drive held at f_p {cfg['f_p_hold_mhz']} MHz (gain {cfg['drive_gain']}); "
              f"detector = coherent power of {cfg['trig_win_ms']:g} ms windows, {cfg['trig_n_consec']} in a "
              f"row > {cfg['trig_snr']:g} x floor -> raw record + {cfg['n_sweeps']} sweep(s) of "
              f"-{cfg['chirp_span_khz']:g} kHz")
    else:
        print(f"  drive: f_p {cfg['f_p_center_mhz']} MHz +/- {cfg['chirp_span_khz'] / 2:g} kHz triangle, "
              f"{cfg['chirp_half_ms']:g} ms each way, gain {cfg['drive_gain']}")
    print(f"  readout LO {run['lo_mhz']:.4f} MHz (f_p/2), tick {cfg['tick_us']:g} us, "
          f"f_res (tier-2 res window) {cfg['f_res_mhz']} MHz")
    if wave_v.size:
        print(f"  attenuator: V_hold {wave_v[0]:.3g} V ({atten_db(run, wave_v[0]):.1f} dB) -> "
              f"V_dip {wave_v.min():.3g} V ({atten_db(run, wave_v.min()):.1f} dB), "
              f"hold {cfg['atten_hold_s']:g} s + {cfg['atten_wave_t_s'][-1]:.2f} s waveform; "
              f"{len(at.get('t', []))} triggers")
    print(f"  tier 1: {nb} blocks of {cfg['t_blk_ms']:g} ms; flagged settling {np.sum(fl & 1)}, "
          f"after-gap {np.sum((fl & 2) > 0)}, trigger {np.sum((fl & 4) > 0)} (trig_snr {cfg['trig_snr']:g})")
    if nr:
        print(f"  tier 2: {nr} records of {cfg['t_rec_ms']:g} ms ({int(np.sum(t2['trigger']))} triggered), "
              f"max clip fraction {np.max(t2['clip_frac']):.2g}")
    print(f"  events: {len(run['events'].get('t', []))}, raw records: {len(run.get('records', {}).get('t', []))}")
    if run["status"].get("entries_lost"):
        st = run["status"]
        print(f"  board: {st['entries_lost']:.3g} accumulator entries lost, {st.get('drain_overruns', 0)} drain "
              f"overruns, {st.get('drain_recoveries', 0)} DMA recoveries")


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
def _tier1_sel(run, tlim=None, valid_only=True):
    t1 = run["tier1"]
    t = rel_t(run, t1["t"])
    m = np.ones(t.size, bool)
    if valid_only:
        m &= (t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0
    if tlim is not None:
        m &= (t >= tlim[0]) & (t <= tlim[1])
    return t, m


def _bin_minmax(t, y, n_max=4000, lo_pct=None):
    """(t, mean, min, max) in at most n_max bins, so a long run plots fast and narrow
    spikes survive (as the min/max band). ``lo_pct``: the lower edge is that percentile
    of the bin instead of its min (for exponential noise the min is ~0, i.e. -inf dB)."""
    if t.size <= n_max:
        return t, y, y, y
    k = int(np.ceil(t.size / n_max))
    n = (t.size // k) * k
    tb = t[:n].reshape(-1, k).mean(1)
    yb = y[:n].reshape(-1, k)
    lo = yb.min(1) if lo_pct is None else np.percentile(yb, lo_pct, axis=1)
    return tb, yb.mean(1), lo, yb.max(1)


def _time_scale(t_span_s):
    if t_span_s > 3 * 3600:
        return 3600.0, "h"
    if t_span_s > 3 * 60:
        return 60.0, "min"
    return 1.0, "s"


def _shade_phases(ax, run, ts, tlim=None):
    """Shade the attenuator ramp-down / ramp-up spans from the tier-1 phase tags."""
    t, _ = _tier1_sel(run, valid_only=False)
    ph = run["tier1"]["phase"].astype(int)
    if t.size == 0:
        return
    edges = np.flatnonzero(np.diff(ph)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, ph.size]
    dt = run["cfg"]["t_blk_ms"] * 1e-3
    for a, b in zip(starts, ends):
        if ph[a] == 0:
            continue
        ax.axvspan(t[a] / ts, (t[b - 1] + dt) / ts, color=PHASE_COLORS[ph[a]], alpha=0.12, lw=0, zorder=0)


# --------------------------------------------------------------------------- #
#  tier 1: in-band power at f_p/2
# --------------------------------------------------------------------------- #
def plot_timeline(run, tlim=None, db=True, rel_floor=True, show_max=True, show_coherent=True,
                  show_vctrl=True, ylim=None, ylim_max=None, ylim_coh=None, n_max=4000,
                  figsize=(16, 9)):
    """The whole session: tier-1 in-band power (block mean and max |A|^2 at f_p/2) vs
    time, the rolling floor and the trigger threshold; tier-2 record times (grey ticks,
    triggered ones red); below, the attenuator V_ctrl (and ZX73 attenuation) with the
    ramp-down (blue) / ramp-up (orange) spans shaded in both panels. With ``show_max`` the
    block max gets its own panel, so the y axes of mean and max are scaled separately.

    Display bins: each plotted point is the mean of the (linear) power of all blocks in
    that bin; the shaded band is the min..max of those blocks. Coherent power: the bin
    mean only, no band.

    ``show_coherent``: also the coherent block power |<A>|^2 = <I>^2 + <Q>^2 (purple),
    with its pure-noise expectation <|A|^2> / N (N ticks per block, purple dashed): only
    a response that keeps its phase over the block rises above that line. Bandwidths (in
    the legend, :func:`_bandwidths`): |A|^2 is the power in B_tick = 1/T_win (~200 kHz),
    the blue trace averages N of them; |<A>|^2 is the power in B_block = B_tick / N
    (~100 Hz), one sample per block with no averaging, so pure noise is exponentially
    distributed around the dashed line. Bins average linear power (then dB), so the purple
    mean line follows the dashed one for noise.

    ``show_vctrl=False`` drops the V_ctrl panel (a long run: thousands of cycles, unreadable).
    ``ylim`` / ``ylim_max`` / ``ylim_coh``: (lo, hi) y range of the block mean / block max /
    coherent panel, in the plotted units (None = auto).

    ``tlim`` (s since start), ``db``: power in dB, ``rel_floor``: relative to the
    rolling floor (else dB counts^2), ``n_max``: at most this many plotted bins
    (mean line + min/max band)."""
    t1, t2, cfg = run["tier1"], run["tier2"], run["cfg"]
    t, m = _tier1_sel(run, tlim)
    ts, tu = _time_scale((t[m][-1] - t[m][0]) if m.any() else 1.0)
    floor = t1["floor"].astype(float)
    ref = floor if rel_floor else 1.0

    def y(p):
        p = np.asarray(p, float) / ref
        return _db(p) if db else p

    def yb(p, lo_pct=None):
        # bin the LINEAR power, then dB: the bin mean of dB values of single-block noise
        # |<A>|^2 (exponential) would sit 2.5 dB under its true mean
        tb, a, lo, hi = _bin_minmax(t[m], (np.asarray(p, float) / ref)[m], n_max, lo_pct)
        return (tb, _db(a), _db(lo), _db(hi)) if db else (tb, a, lo, hi)

    lab_mean, lab_max, lab_coh, lab_noise = _power_labels(run)
    fig, ax, axm, axc, axv = _timeline_axes(figsize, show_coherent, show_max, show_vctrl)
    tb, ym, ylo, yhi = yb(t1["p_mean"])
    ax.fill_between(tb / ts, ylo, yhi, color=_PALETTE[0], alpha=0.25, lw=0, label="min..max per bin")
    ax.plot(tb / ts, ym, color=_PALETTE[0], lw=_LW, label=lab_mean)
    if show_max:
        tb, _, _, ymx = yb(t1["p_max"])
        axm.plot(tb / ts, ymx, color=_PALETTE[2], lw=_LW * 0.7, label=lab_max + ", max per bin")
        _finish_max(axm, db, rel_floor)
    if show_coherent:
        tb, yc, _, _ = yb(_coherent(t1))
        axc.plot(tb / ts, yc, color=_PALETTE[4], lw=_LW, label=lab_coh)
        tb, yn, _, _ = yb(t1["p_mean"] / _n_ticks(run))
        axc.plot(tb / ts, yn, "k--", lw=_LW_REF, zorder=3, label=lab_noise)
        _finish_coherent(axc, run, ts, db, rel_floor)
    if not rel_floor:
        tb, fm, _, _ = yb(floor)
        ax.plot(tb / ts, fm, "k--", lw=_LW_REF, zorder=1, label="rolling floor")
        tb, thr, _, _ = yb(floor * cfg["trig_snr"])
        ax.plot(tb / ts, thr, color="tab:red", ls=":", lw=1.5, label=f"trigger ({cfg['trig_snr']:g} x floor)")
    else:
        ax.axhline(y(1.0) if not db else 0.0, color="k", ls="--", lw=_LW_REF, zorder=1, label="rolling floor")
        if not run.get("triggered"):      # triggered mode: trig_snr is on the 1 ms window metric
            ax.axhline(_db(cfg["trig_snr"]) if db else cfg["trig_snr"], color="tab:red", ls=":", lw=1.5,
                       label=f"trigger ({cfg['trig_snr']:g} x floor)")
    # triggered mode: FLAG_TRIGGER marks a 1 ms window over the board's threshold, not this power
    trig = (t1["flags"] & FLAG_TRIGGER) > 0 if not run.get("triggered") else np.zeros(t.size, bool)
    if np.any(trig & m):
        ax.plot(t[trig & m] / ts, y(t1["p_mean"])[trig & m], "v", color="tab:red", ms=7, label="triggered block")
    if len(t2.get("t", [])):
        tr = rel_t(run, t2["t"])
        sel = (tr >= t[m][0]) & (tr <= t[m][-1]) if m.any() else np.ones(tr.size, bool)
        trg = t2["trigger"].astype(bool)
        ax.plot(tr[sel & ~trg] / ts, np.zeros((sel & ~trg).sum()), "|", color="0.4", ms=14,
                transform=ax.get_xaxis_transform(), label="tier-2 record")
        if np.any(sel & trg):
            ax.plot(tr[sel & trg] / ts, np.zeros((sel & trg).sum()), "|", color="tab:red", ms=14,
                    transform=ax.get_xaxis_transform(), label="triggered record")
    unit = "counts$^2$"
    ax.set_ylabel(("power / floor (dB)" if rel_floor else f"power (dB {unit})") if db else
                  ("power / floor" if rel_floor else f"power ({unit})"))
    drv = (f"drive held at {cfg['f_p_hold_mhz']:g} MHz" if run.get("triggered") else
           f"drive chirp $\\pm${cfg['chirp_span_khz'] / 2:g} kHz on")
    ax.set_title(f"RID {run['rid']}: in-band power at $f_p/2$ = {run['lo_mhz']:.3f} MHz "
                 f"({cfg['t_blk_ms']:g} ms blocks, {drv})")
    ax.legend(loc="upper left", ncol=3, fontsize=11)

    if show_vctrl:
        tb, vm, vlo, vhi = _bin_minmax(t[m], t1["v_ctrl"][m].astype(float), n_max)
        if tb.size < m.sum():
            # binned: a bin spans most of a cycle, so its mean V_ctrl is meaningless; show the
            # min and max V_ctrl of each attenuator cycle (rep) instead
            # (runs of equal rep: the rep count restarts with each board session)
            rep, v = t1["rep"][m].astype(int), t1["v_ctrl"][m].astype(float)
            i0 = np.r_[0, np.flatnonzero(np.diff(rep)) + 1]
            tr = np.add.reduceat(t[m], i0) / np.diff(np.r_[i0, rep.size])
            axv.plot(tr / ts, np.maximum.reduceat(v, i0), color="k", lw=_LW * 0.6, label="max per cycle")
            axv.plot(tr / ts, np.minimum.reduceat(v, i0), color="tab:blue", lw=_LW * 0.6, label="min per cycle")
            axv.legend(loc="center left", fontsize=10, ncol=2)
        else:
            axv.plot(tb / ts, vm, color="k", lw=_LW * 0.6)
        axv.set_ylabel("$V_{ctrl}$ (V)")
        axd = axv.twinx()
        lo, hi = axv.get_ylim()
        axd.set_ylim(atten_db(run, lo), atten_db(run, hi))
        axd.set_ylabel("ZX73 atten (dB)")
    tas = rel_t(run, run["atten"].get("t", []))
    tas = tas[(tas >= t[m][0]) & (tas <= t[m][-1])] if m.any() else tas
    if tas.size <= 60:                # a long run: thousands of cycles, lines and shading would bury it
        if axv is not None:
            for ta in tas:
                axv.axvline(ta / ts, color="tab:green", lw=1, ls="--")
        for a in (ax, axm, axc, axv):
            if a is not None:
                _shade_phases(a, run, ts)
    _set_ylims((ax, ylim), (axm, ylim_max), (axc, ylim_coh))
    axb = axv if axv is not None else fig.axes[-1]
    axb.set_xlabel(f"time since start ({tu})")
    if tlim is not None:
        axb.set_xlim(tlim[0] / ts, tlim[1] / ts)
    return fig


def _set_ylims(*pairs):
    """Apply user (lo, hi) y ranges to (axis, ylim) pairs; None axis or ylim is skipped."""
    for a, yl in pairs:
        if a is not None and yl is not None:
            a.set_ylim(*yl)


def _timeline_axes(figsize, show_coherent, show_max=False, show_vctrl=True):
    """(fig, ax mean power, ax max power or None, ax coherent or None, ax V_ctrl or None),
    x shared."""
    rows = [("mean", 3)] + ([("max", 1.8)] if show_max else []) + \
           ([("coh", 1.8)] if show_coherent else []) + ([("v", 1.2)] if show_vctrl else [])
    h = sum(r for _, r in rows) / 4.2
    fig, axs = plt.subplots(len(rows), 1, figsize=(figsize[0], figsize[1] * h), sharex=True,
                            gridspec_kw={"height_ratios": [r for _, r in rows], "hspace": 0.06})
    a = dict(zip([k for k, _ in rows], axs))
    return fig, a["mean"], a.get("max"), a.get("coh"), a.get("v")


def _finish_max(axm, db, rel_floor):
    axm.set_ylabel(("max / floor (dB)" if rel_floor else "max (dB counts$^2$)") if db else
                   ("max / floor" if rel_floor else "max (counts$^2$)"), fontsize=12)
    axm.legend(loc="upper left", fontsize=11)


def _finish_coherent(axc, run, ts, db, rel_floor):
    axc.set_ylabel(("coherent / floor (dB)" if rel_floor else "coherent (dB counts$^2$)") if db else
                   ("coherent / floor" if rel_floor else "coherent (counts$^2$)"), fontsize=12)
    axc.legend(loc="upper left", ncol=2, fontsize=11)


def _coherent(t1):
    """Coherent block power |<A>|^2 = <I>^2 + <Q>^2 (counts^2)."""
    return t1["i_mean"].astype(float) ** 2 + t1["q_mean"].astype(float) ** 2


def _n_ticks(run):
    """Accumulator windows per tier-1 block."""
    return int(run["meta"].get("block_passes",
                               round(run["cfg"]["t_blk_ms"] / run["cfg"]["tick_us"] * 1e3)))


def _bandwidths(run):
    """Noise bandwidths (Hz) of the two tier-1 powers: (B_tick, B_block).

    A is a boxcar sum over one accumulator window T_win (readout_length samples at f_out,
    ~4.8 us of the 5 us tick), so |A|^2 sees B_tick = 1/T_win (~200 kHz); <|A|^2> only
    averages N of those. <A> is one boxcar N windows long: B_block = 1/(N T_win) (~100 Hz),
    with no averaging. Hence the noise expectation |<A>|^2 = <|A|^2> / N = B_block / B_tick."""
    meta = run["meta"]
    if "readout_length" in meta and "f_out_hz" in meta:
        t_win = meta["readout_length"] / meta["f_out_hz"]
    else:
        t_win = meta.get("tick_s", run["cfg"]["tick_us"] * 1e-6)
    return 1.0 / t_win, 1.0 / (_n_ticks(run) * t_win)


def _fmt_hz(f):
    return f"{f / 1e6:.3g} MHz" if f >= 1e6 else f"{f / 1e3:.3g} kHz" if f >= 1e3 else f"{f:.3g} Hz"


def _power_labels(run):
    """Legend labels (block mean, block max, coherent, noise expectation) with their bandwidths."""
    b_tick, b_blk = _bandwidths(run)
    n = _n_ticks(run)
    return (f"block mean $|A|^2$ ($B$ = {_fmt_hz(b_tick)}, {n} avg)",
            f"block max $|A|^2$ ($B$ = {_fmt_hz(b_tick)})",
            rf"$|\langle A\rangle|^2$ (coherent, $B$ = {_fmt_hz(b_blk)}, no avg)",
            rf"noise expectation $\langle|A|^2\rangle/N$ (noise in {_fmt_hz(b_blk)})")


def plot_timeline_raw(run, tlim, db=True, rel_floor=True, records=True, show_coherent=True,
                      show_max=True, ylim=None, ylim_max=None, ylim_coh=None, max_blocks=200000,
                      marker=".", ms=4, figsize=(16, 9)):
    """``tlim`` (s since start) of :func:`plot_timeline` with NO display binning: every 10 ms
    tier-1 block is drawn as its own step (block mean |A|^2 blue, block max green, and with
    ``show_coherent`` |<A>|^2 purple next to its noise expectation <|A|^2>/N, dashed),
    settling blocks included (open markers), plus V_ctrl per block below.

    A block (one chirp period, 2000 ticks) is the finest tier-1 data the board saves. Inside a
    block, only the tier-2 DDR4 records go finer: with ``records=True`` every record that falls
    in ``tlim`` is overlaid at its native 5 us resolution (|A|^2 rebuilt from its +/-roi_half
    ROI, red), on the same scale (/ the block floor when ``rel_floor``). In dB the y axis is
    cut at the records' 5th percentile: single 5 us noise samples dip tens of dB.

    |<A>|^2 is one unaveraged sample per block (B_block ~100 Hz, :func:`_bandwidths`): for
    noise it scatters exponentially about the dashed <|A|^2>/N, so in dB it sits mostly below
    it (median -1.6 dB, mean of the dB -2.5 dB) while its linear mean is on the line.

    ``ylim`` / ``ylim_max`` / ``ylim_coh``: (lo, hi) y range of the block mean / block max /
    coherent panel, in the plotted units (None = auto)."""
    t1, t2, cfg = run["tier1"], run["tier2"], run["cfg"]
    t = rel_t(run, t1["t"])
    m = (t >= tlim[0]) & (t <= tlim[1])
    if not m.any():
        raise ValueError(f"no tier-1 blocks in tlim {tlim} s (session is 0-{t[-1]:.1f} s)")
    if m.sum() > max_blocks:
        raise ValueError(f"{m.sum()} blocks in tlim - narrow it (or raise max_blocks), or use plot_timeline")
    dt = cfg["t_blk_ms"] * 1e-3
    floor = t1["floor"].astype(float)
    ts, tu = _time_scale(tlim[1] - tlim[0])
    if ts == 1.0 and tlim[1] - tlim[0] < 0.5:
        ts, tu = 1e-3, "ms"

    def y(p, ref):
        p = np.asarray(p, float) / (ref if rel_floor else 1.0)
        return _db(p) if db else p

    settle = (t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) > 0
    fig, ax, axm, axc, axv = _timeline_axes(figsize, show_coherent, show_max)
    # step "post" over [t, t + t_blk]: append the last block's end so it gets its full width
    te = np.r_[t[m], t[m][-1] + dt] / ts
    lab_mean, lab_max, lab_coh, lab_noise = _power_labels(run)
    curves = [(ax, t1["p_mean"], _PALETTE[0], lab_mean)]
    if show_max:
        curves.append((axm, t1["p_max"], _PALETTE[2], lab_max))
    if show_coherent:
        curves.append((axc, _coherent(t1), _PALETTE[4], lab_coh))
        yn = y(t1["p_mean"] / _n_ticks(run), floor)[m]
        axc.step(te, np.r_[yn, yn[-1]], where="post", color="k", ls="--", lw=_LW_REF, zorder=4,
                 label=lab_noise)
    for i, (ax, pw, c, lab) in enumerate(curves):
        yy = y(pw, floor)[m]
        ax.step(te, np.r_[yy, yy[-1]], where="post", color=c, lw=_LW, label=lab, zorder=3)
        if marker:
            mid = (t[m] + dt / 2) / ts
            ax.plot(mid[~settle[m]], yy[~settle[m]], marker, color=c, ms=ms, zorder=3)
            if np.any(settle[m]):
                ax.plot(mid[settle[m]], yy[settle[m]], "o", mfc="none", mec=c, ms=ms + 3, zorder=3,
                        label="settling block" if i == 0 else None)
    ax = curves[0][0]
    if show_max:
        _finish_max(axm, db, rel_floor)
    if show_coherent:
        _finish_coherent(axc, run, ts, db, rel_floor)
    fl = y(floor, floor)[m] if rel_floor else y(floor, 1)[m]
    ax.step(te, np.r_[fl, fl[-1]], where="post", color="k", ls="--", lw=_LW_REF, zorder=1,
            label="rolling floor")
    if not run.get("triggered"):
        thr = y(floor * cfg["trig_snr"], floor)[m]
        ax.step(te, np.r_[thr, thr[-1]], where="post", color="tab:red", ls=":", lw=1.5,
                label=f"trigger ({cfg['trig_snr']:g} x floor)")

    n_rec, rec_lo = 0, []
    if records and len(t2.get("t", [])) and "roi" in t2:
        tr = rel_t(run, t2["t"])
        T = cfg["t_rec_ms"] * 1e-3
        for j in np.flatnonzero((tr + T >= tlim[0]) & (tr <= tlim[1])):
            tt, iq = roi_iq(run, j)
            k = np.clip(np.searchsorted(t, tr[j] + tt, side="right") - 1, 0, t.size - 1)
            yy = y(np.abs(iq) ** 2, floor[k])
            ax.plot((tr[j] + tt) / ts, yy, color="tab:red", lw=_LW * 0.5, alpha=0.8, zorder=2,
                    label=f"tier-2 record, 5 us ($\\pm${cfg['roi_half_khz']:g} kHz ROI)"
                    if n_rec == 0 else None)
            rec_lo.append(np.nanpercentile(yy, 5))
            n_rec += 1
    if n_rec and db:
        # single 5 us samples of noise dip tens of dB (exponential power distribution): keep
        # the blocks readable, clip the deepest 5 % of the record samples
        blk = y(t1["p_mean"], floor)[m]
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(np.min(blk), np.min(rec_lo)) - 1, hi)
    _shade_phases(ax, run, ts)
    ax.set_ylabel(("power / floor (dB)" if rel_floor else "power (dB counts$^2$)") if db else
                  ("power / floor" if rel_floor else "power (counts$^2$)"))
    ax.set_title(f"RID {run['rid']}: {tlim[0]:g}-{tlim[1]:g} s, every {cfg['t_blk_ms']:g} ms block "
                 f"({m.sum()} blocks, {n_rec} tier-2 records), no binning")
    ax.legend(loc="upper left", ncol=3, fontsize=11)

    v = t1["v_ctrl"][m].astype(float)
    axv.step(te, np.r_[v, v[-1]], where="post", color="k", lw=_LW)
    axv.set_ylabel("$V_{ctrl}$ (V)")
    axd = axv.twinx()
    lo, hi = axv.get_ylim()
    axd.set_ylim(atten_db(run, lo), atten_db(run, hi))
    axd.set_ylabel("ZX73 atten (dB)")
    for ta in rel_t(run, run["atten"].get("t", [])):
        if tlim[0] <= ta <= tlim[1]:
            axv.axvline(ta / ts, color="tab:green", lw=1, ls="--")
    for a in (axv, axm, axc):
        if a is not None:
            _shade_phases(a, run, ts)
    _set_ylims((ax, ylim), (axm, ylim_max), (axc, ylim_coh))
    axv.set_xlabel(f"time since start ({tu})")
    axv.set_xlim(tlim[0] / ts, tlim[1] / ts)
    return fig


def plot_vs_vctrl(run, reps=None, db=True, rel_floor=True, bins=60, figsize=(16, 6)):
    """Tier-1 power vs the attenuator V_ctrl (the f_secular axis): left, every block of the
    ramps (ramp down blue, ramp up orange, one shade per repetition); right, the median
    over repetitions in ``bins`` V_ctrl bins (quartiles shaded), down and up separately, with
    the hold-level blocks (median +/- quartiles) as the black reference.

    ``reps``: attenuator repetitions to use (None = all with a ramp)."""
    t1 = run["tier1"]
    _, m = _tier1_sel(run)
    ph, rep = t1["phase"].astype(int), t1["rep"].astype(int)
    if reps is not None:
        m &= np.isin(rep, np.atleast_1d(reps))
    p = t1["p_mean"].astype(float) / (t1["floor"].astype(float) if rel_floor else 1.0)
    y = _db(p) if db else p
    v = t1["v_ctrl"].astype(float)
    rep_list = np.unique(rep[m & (ph > 0)])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for phase, cmap in ((1, "Blues"), (2, "Oranges")):
        cm = plt.get_cmap(cmap)
        for i, r in enumerate(rep_list):
            s = m & (ph == phase) & (rep == r)
            c = cm(0.45 + 0.5 * i / max(1, len(rep_list) - 1))
            a1.plot(v[s], y[s], ".", color=c, ms=3, label=f"{PHASE_NAMES[phase]}" if i == 0 else None)
    hold = m & (ph == 0)
    edges = np.linspace(np.nanmin(v[m]), np.nanmax(v[m]) + 1e-9, bins + 1)
    vc = 0.5 * (edges[1:] + edges[:-1])
    if hold.any():
        q = np.nanpercentile(y[hold], [25, 50, 75])
        for a in (a1, a2):
            a.axhline(q[1], color="k", ls="--", lw=_LW_REF, zorder=1, label="hold (median)")
        a2.axhspan(q[0], q[2], color="0.45", alpha=0.25, lw=0, zorder=0)
    for phase in (1, 2):
        s = m & (ph == phase)
        if not s.any():
            continue
        idx = np.digitize(v[s], edges) - 1
        qs = np.full((3, bins), np.nan)
        for b in range(bins):
            yy = y[s][idx == b]
            if yy.size:
                qs[:, b] = np.nanpercentile(yy, [25, 50, 75])
        c = PHASE_COLORS[phase]
        a2.fill_between(vc, qs[0], qs[2], color=c, alpha=0.25, lw=0)
        a2.plot(vc, qs[1], "-", color=c, lw=_LW * 1.5, label=f"{PHASE_NAMES[phase]} (median)")
    for a in (a1, a2):
        a.set_xlabel("$V_{ctrl}$ (V)")
        top = a.secondary_xaxis("top", functions=(lambda x: atten_db(run, x),
                                                   lambda d: np.interp(d, *_inv_atten())))
        top.set_xlabel("ZX73 atten (dB)")
        a.legend(fontsize=11)
    a1.set_ylabel(("power / floor (dB)" if rel_floor else "power (dB counts$^2$)") if db else "power")
    a1.set_title(f"RID {run['rid']}: every block ({len(rep_list)} reps)", fontsize=13)
    a2.set_title(f"median over reps, {bins} bins", fontsize=13)
    fig.tight_layout()
    return fig


def _inv_atten():
    v = np.asarray(VA.ZX73_VCTRL, float)
    a = atten_db(None, v)
    o = np.argsort(a)
    return a[o], v[o]


def plot_reps(run, reps=None, db=True, rel_floor=True, figsize=(16, 7)):
    """Tier-1 power of each attenuator repetition vs the time since its TTL edge (one colour
    per repetition, from just before the edge to the next one), with V_ctrl below."""
    t1, at = run["tier1"], run["atten"]
    if not len(at.get("t", [])):
        raise ValueError("no attenuator triggers in this session")
    t, m = _tier1_sel(run)
    rep = t1["rep"].astype(int)
    p = t1["p_mean"].astype(float) / (t1["floor"].astype(float) if rel_floor else 1.0)
    y = _db(p) if db else p
    ta = rel_t(run, at["t"])
    reps = at["rep"].astype(int) if reps is None else np.atleast_1d(reps)
    pre = min(2.0, 0.2 * run["cfg"]["atten_hold_s"])

    fig, (ax, axv) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.06})
    for i, r in enumerate(reps):
        k = np.flatnonzero(at["rep"] == r)
        if not k.size:
            continue
        t_edge = ta[k[0]]
        t_next = ta[k[0] + 1] if k[0] + 1 < ta.size else np.inf
        s = m & (t >= t_edge - pre) & (t < t_next - pre)
        c = _PALETTE[i % len(_PALETTE)]
        ax.plot(t[s] - t_edge, y[s], color=c, lw=_LW, label=f"rep {r}")
        axv.plot(t[s] - t_edge, t1["v_ctrl"][s], color=c, lw=_LW)
    ax.axhline(0 if (db and rel_floor) else (1 if rel_floor else np.nan), color="k", ls="--",
               lw=_LW_REF, zorder=1)
    ax.set_ylabel("power / floor (dB)" if (db and rel_floor) else "power")
    ax.set_title(f"RID {run['rid']}: in-band power per attenuator cycle")
    ax.legend(ncol=min(len(reps), 8), fontsize=10, loc="upper right")
    axv.set_ylabel("$V_{ctrl}$ (V)")
    axv.set_xlabel("time since the AWG trigger (s)")
    return fig


def plot_iq(run, tlim=None, n_max=20000, figsize=(14, 6)):
    """Tier-1 block mean I/Q (coherent average at f_p/2 over the whole chirp period):
    the IQ plane coloured by time, and |<A>|^2 vs time. A coherent parametric response would
    show as a non-zero mean; incoherent noise averages towards 0."""
    t1 = run["tier1"]
    t, m = _tier1_sel(run, tlim)
    i, q = t1["i_mean"][m].astype(float), t1["q_mean"][m].astype(float)
    tt = t[m]
    k = max(1, int(np.ceil(tt.size / n_max)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1, 1.6]})
    sc = a1.scatter(i[::k], q[::k], c=tt[::k], s=3, cmap="viridis")
    a1.set_aspect("equal", "datalim")
    a1.set_xlabel("mean I (counts)")
    a1.set_ylabel("mean Q (counts)")
    fig.colorbar(sc, ax=a1, label="t (s)")
    a2.plot(tt, i, color=_PALETTE[0], lw=_LW, label="I")
    a2.plot(tt, q, color=_PALETTE[1], lw=_LW, label="Q")
    a2.set_xlabel("time since start (s)")
    a2.set_ylabel("block mean (counts)")
    a2.legend()
    fig.suptitle(f"RID {run['rid']}: tier-1 coherent mean at $f_p/2$")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
#  tier 2: DDR4 records
# --------------------------------------------------------------------------- #
def tier2_table(run):
    """One line per tier-2 record: time, attenuator tags, scalars."""
    t2 = run["tier2"]
    print(f"{'#':>3} {'t (s)':>8} {'trig':>4} {'rep':>3} {'phase':>9} {'Vctrl':>5} {'atten':>5} "
          f"{'P(fp/2) dB':>10} {'P(fp) dB':>8} {'floor dB':>8} {'ROI pk kHz':>10} {'ROI pk dB':>9} {'clip':>6}")
    for j in range(len(t2.get("t", []))):
        f_pk = run["sideband"] * (t2["roi_peak_f_hz"][j]) / 1e3
        print(f"{j:3d} {rel_t(run, t2['t'][j]):8.2f} {int(t2['trigger'][j]):4d} {int(t2['rep'][j]):3d} "
              f"{PHASE_NAMES[int(t2['phase'][j])]:>9} {t2['v_ctrl'][j]:5.2f} {float(atten_db(run, t2['v_ctrl'][j])):5.1f} "
              f"{_db(t2['p_half'][j]):10.1f} {_db(t2['p_drive'][j]):8.1f} {_db(t2['floor'][j]):8.1f} "
              f"{f_pk:10.2f} {_db(t2['roi_peak_p'][j]):9.1f} {t2['clip_frac'][j]:6.2g}")


def _records(run, records):
    n = len(run["tier2"].get("t", []))
    if records is None:
        return np.arange(n)
    r = np.atleast_1d(records).astype(int)
    return np.where(r < 0, r + n, r)


def _band_axis(run, j):
    t2 = run["tier2"]
    nb = t2["band_mean_db"].shape[1]
    return _rf_mhz(run, t2["band_f0_hz"][j] + (np.arange(nb) + 0.5) * t2["band_df_hz"][j])


def _res_axis(run, j):
    t2 = run["tier2"]
    nb = t2["res_mean"].shape[1]
    return _rf_mhz(run, t2["res_f0_hz"][j] + (np.arange(nb) + 0.5) * t2["res_df_hz"][j])


def _roi_axis(run, j):
    t2 = run["tier2"]
    nb = t2["roi"].shape[1]
    return _rf_mhz(run, t2["roi_f0_hz"][j] + np.arange(nb) * t2["df_hz"][j])


def _ref_label(run, recs):
    return f"median of all {len(run['tier2']['t'])} records"


def plot_tier2_band(run, records=None, which="mean", xlim=None, max_curves=8, figsize=(16, 6)):
    """Full-band spectra (LO +/- fs/2, 4096 bins, Hann) of the chosen tier-2 records, on the
    median over all records (black dashed, the reference). Red dashed: the drive f_p;
    purple dashed: f_p/2 (the readout LO); green dotted: f_res. ``which``: "mean" or "max"
    (per-bin max of the re-binned FFT bins)."""
    t2, cfg = run["tier2"], run["cfg"]
    key = "band_%s_db" % which
    recs = _records(run, records)[:max_curves] if records is not None else \
        np.unique(np.linspace(0, len(t2["t"]) - 1, min(max_curves, len(t2["t"]))).astype(int))
    f = _band_axis(run, 0)
    o = np.argsort(f)
    ref = np.median(t2[key].astype(float), axis=0)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(f[o], ref[o], "k--", lw=_LW_REF, zorder=1, label=_ref_label(run, recs))
    for i, j in enumerate(recs):
        ax.plot(_band_axis(run, j)[o], t2[key][j].astype(float)[o], color=_PALETTE[i % len(_PALETTE)],
                lw=_LW * 0.8, zorder=2, label=_rec_label(run, j))
    _mark_lines(ax, run)
    ax.set_xlabel("RF frequency (MHz)")
    ax.set_ylabel("power (dB counts$^2$, Hann)")
    ax.set_title(f"RID {run['rid']}: tier-2 full band ({which}, {t2['band_df_hz'][0] / 1e3:.0f} kHz bins, "
                 f"{cfg['t_rec_ms']:g} ms records)")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig


def _rec_label(run, j):
    t2 = run["tier2"]
    tag = " TRIG" if t2["trigger"][j] else ""
    return (f"#{j} t={rel_t(run, t2['t'][j]):.1f}s rep {int(t2['rep'][j])} "
            f"{PHASE_NAMES[int(t2['phase'][j])]} {t2['v_ctrl'][j]:.2f}V{tag}")


def _mark_lines(ax, run):
    cfg = run["cfg"]
    lo, hi = ax.get_xlim()
    for f, kw, lab in ((cfg["f_p_center_mhz"], dict(color="tab:red", ls="--"), "$f_p$"),
                       (run["lo_mhz"], dict(color="tab:purple", ls="--"), "$f_p/2$"),
                       (cfg["f_res_mhz"], dict(color="tab:green", ls=":"), "$f_{res}$")):
        if lo <= f <= hi:
            ax.axvline(f, lw=1.3, label=lab, **kw)


def plot_tier2_res(run, records=None, which="mean", max_curves=8, figsize=(16, 6)):
    """The resonator window (f_res +/- res_half_khz, re-binned to res_bin_khz) of the chosen
    records on the median over all records (black dashed)."""
    t2, cfg = run["tier2"], run["cfg"]
    key = "res_%s" % which
    recs = _records(run, records)[:max_curves] if records is not None else \
        np.unique(np.linspace(0, len(t2["t"]) - 1, min(max_curves, len(t2["t"]))).astype(int))
    f = _res_axis(run, 0)
    o = np.argsort(f)
    ref = _db(np.median(t2[key].astype(float), axis=0))
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(f[o], ref[o], "k--", lw=_LW_REF, zorder=1, label=_ref_label(run, recs))
    for i, j in enumerate(recs):
        ax.plot(_res_axis(run, j)[o], _db(t2[key][j])[o], color=_PALETTE[i % len(_PALETTE)],
                lw=_LW * 0.8, zorder=2, label=_rec_label(run, j))
    _mark_lines(ax, run)
    ax.set_xlabel("RF frequency (MHz)")
    ax.set_ylabel("power (dB counts$^2$, Hann)")
    ax.set_title(f"RID {run['rid']}: tier-2 resonator window ({which}, {t2['res_df_hz'][0] / 1e3:g} kHz bins)")
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig


def plot_tier2_waterfall(run, product="band", which="mean", xlim=None, clim=None, figsize=(16, 8)):
    """All tier-2 records as a waterfall (record time vertical), ``product`` = "band", "res"
    or "roi", with the record's V_ctrl on the right."""
    t2 = run["tier2"]
    if product == "band":
        Z, f = t2["band_%s_db" % which].astype(float), _band_axis(run, 0)
    elif product == "res":
        Z, f = _db(t2["res_%s" % which]), _res_axis(run, 0)
    elif product == "roi":
        Z, f = _db(np.abs(t2["roi"]) ** 2), _roi_axis(run, 0)
    else:
        raise ValueError(product)
    o = np.argsort(f)
    f, Z = f[o], Z[:, o]
    if xlim is not None:
        s = (f >= xlim[0]) & (f <= xlim[1])
        f, Z = f[s], Z[:, s]
    tr = rel_t(run, t2["t"])
    ts, tu = _time_scale(tr[-1] - tr[0] if tr.size > 1 else 1)
    if clim is None:
        clim = np.percentile(Z, [2, 99.8])
    fig, (ax, axv) = plt.subplots(1, 2, figsize=figsize, sharey=True,
                                  gridspec_kw={"width_ratios": [6, 1], "wspace": 0.04})
    # records are not evenly spaced (triggers) -> pcolormesh on the record index edges
    y = tr / ts
    ye = np.r_[y[0] - 0.5 * (y[1] - y[0] if y.size > 1 else 1), 0.5 * (y[1:] + y[:-1]),
               y[-1] + 0.5 * (y[-1] - y[-2] if y.size > 1 else 1)]
    fe = np.r_[f[0] - 0.5 * (f[1] - f[0]), 0.5 * (f[1:] + f[:-1]), f[-1] + 0.5 * (f[-1] - f[-2])]
    pc = ax.pcolormesh(fe, ye, Z, vmin=clim[0], vmax=clim[1], cmap="magma", shading="flat")
    fig.colorbar(pc, ax=axv, label="dB counts$^2$", pad=0.25)
    ax.set_xlabel("RF frequency (MHz)")
    ax.set_ylabel(f"record time ({tu})")
    ax.set_title(f"RID {run['rid']}: tier-2 {product} ({which if product != 'roi' else 'rect, |X|$^2$'})")
    axv.plot(t2["v_ctrl"], y, ".-", color="k", lw=1, ms=4)
    axv.set_xlabel("$V_{ctrl}$ (V)")
    return fig


def roi_iq(run, j):
    """(t_s, iq) of tier-2 record ``j``: the band-limited complex trace around f_p/2
    (+/- roi_half_khz, one sample per 1 / (2 roi_half) ~ 5 us), ADC counts, RF sense
    (conjugated when the DDC is flipped). Same as spectrum_proc.roi_to_iq."""
    t2 = run["tier2"]
    c = np.asarray(t2["roi"][j], np.complex128)
    L = c.size
    M = (L - 1) // 2
    mm = np.arange(L)
    y = np.fft.ifft(c) * L * np.exp(-2j * np.pi * M * mm / L)
    if run["sideband"] < 0:
        y = np.conj(y)
    return mm / (L * float(t2["df_hz"][j])), y


def plot_roi_record(run, j, nfft=64, figsize=(16, 10)):
    """One tier-2 record around f_p/2: (top left) the ROI spectrum (rect window, 100 Hz bins)
    on the median over all records (black dashed), the drive's f_p/2 sweep range shaded;
    (top right) the record's power |A|^2 vs time (5 us samples) with the programmed f_p/2 - LO
    on the right axis; (bottom left) a spectrogram of the record (``nfft`` samples per frame)
    with the programmed f_p/2 trajectory (white dashed): a parametric response follows it;
    (bottom right) |A|^2 vs the instantaneous f_p/2, the down and up halves of the chirp
    separately."""
    t2, cfg = run["tier2"], run["cfg"]
    j = int(_records(run, j)[0])
    f = (_roi_axis(run, j) - run["lo_mhz"]) * 1e3            # kHz rel. f_p_center/2
    o = np.argsort(f)
    P = _db(np.abs(t2["roi"][j]) ** 2)
    ref = _db(np.median(np.abs(t2["roi"]) ** 2, axis=0))
    tt, iq = roi_iq(run, j)
    tick_s = run["meta"].get("tick_s", cfg["tick_us"] * 1e-6)
    fdrv = drive_offset_khz(run, t2["tick0"][j] + tt / tick_s) / 2      # f_p/2 - LO, kHz
    half_span = cfg["chirp_span_khz"] / 4

    fig, axs = plt.subplots(2, 2, figsize=figsize)
    a = axs[0, 0]
    a.plot(f[o], ref[o], "k--", lw=_LW_REF, zorder=1, label="median of all records")
    a.plot(f[o], P[o], color=_PALETTE[0], lw=_LW * 0.8, zorder=2, label=f"record #{j}")
    a.axvspan(-half_span, half_span, color="tab:red", alpha=0.08, lw=0, label="$f_p/2$ sweep")
    a.set_xlabel(f"RF - {run['lo_mhz']:.4f} MHz (kHz)")
    a.set_ylabel("$|X|^2$ (dB counts$^2$)")
    a.legend(fontsize=10)

    a = axs[0, 1]
    pw = np.abs(iq) ** 2
    a.plot(tt * 1e3, pw, color=_PALETTE[0], lw=_LW * 0.6)
    a.axhline(np.median(pw), color="k", ls="--", lw=_LW_REF, zorder=1)
    a.set_xlabel("time in record (ms)")
    a.set_ylabel("$|A|^2$ (counts$^2$), ROI band")
    b = a.twinx()
    b.plot(tt * 1e3, fdrv, color="tab:red", lw=1, ls="--")
    b.set_ylabel("$f_p/2$ - LO (kHz)", color="tab:red")

    a = axs[1, 0]
    dt = tt[1] - tt[0]
    a.specgram(iq, NFFT=nfft, Fs=1 / dt / 1e3, noverlap=nfft * 3 // 4, sides="twosided",
               scale="dB", cmap="magma", xextent=(0, tt[-1] * 1e3))
    a.plot(tt * 1e3, fdrv, "w--", lw=1.2)
    a.set_xlabel("time in record (ms)")
    a.set_ylabel("RF - LO (kHz)")
    a.set_title(f"spectrogram, {nfft * dt * 1e6:.0f} us frames", fontsize=12)

    a = axs[1, 1]
    down = np.gradient(fdrv) < 0
    k = 8
    for s, c, lab in ((down, PHASE_COLORS[1], "chirp down"), (~down, PHASE_COLORS[2], "chirp up")):
        x, yy = fdrv[s], pw[s]
        oo = np.argsort(x)
        xs, ys = x[oo], yy[oo]
        n = (xs.size // k) * k
        a.plot(xs, ys, ".", color=c, ms=2, alpha=0.4)
        if n:
            a.plot(xs[:n].reshape(-1, k).mean(1), ys[:n].reshape(-1, k).mean(1), "-", color=c,
                   lw=_LW * 1.5, label=lab)
    a.axhline(np.median(pw), color="k", ls="--", lw=_LW_REF, zorder=1)
    a.set_xlabel("instantaneous $f_p/2$ - LO (kHz)")
    a.set_ylabel("$|A|^2$ (counts$^2$)")
    a.legend(fontsize=10)
    fig.suptitle(f"RID {run['rid']}: {_rec_label(run, j)}", fontsize=14)
    fig.tight_layout()
    return fig


def plot_tier2_scalars(run, figsize=(16, 7)):
    """Tier-2 scalars vs time: power at f_p/2 and at the drive leakage f_p, the band floor,
    the ROI peak (and where it is), the ADC clip fraction."""
    t2 = run["tier2"]
    tr = rel_t(run, t2["t"])
    ts, tu = _time_scale(tr[-1] - tr[0] if tr.size > 1 else 1)
    x = tr / ts
    fig, (a1, a2) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"hspace": 0.06})
    a1.plot(x, _db(t2["floor"]), "k--", lw=_LW_REF, zorder=1, label="band floor (median)")
    for key, c, lab in (("p_half", _PALETTE[0], "$P(f_p/2)$"), ("p_drive", _PALETTE[3], "$P(f_p)$ leakage"),
                        ("roi_peak_p", _PALETTE[2], "ROI peak")):
        a1.plot(x, _db(t2[key]), ".-", color=c, lw=_LW, ms=6, label=lab)
    trg = t2["trigger"].astype(bool)
    if trg.any():
        a1.plot(x[trg], _db(t2["roi_peak_p"][trg]), "v", color="tab:red", ms=9, label="triggered")
    a1.set_ylabel("dB counts$^2$")
    a1.legend(ncol=5, fontsize=10)
    a1.set_title(f"RID {run['rid']}: tier-2 scalars")
    a2.plot(x, run["sideband"] * t2["roi_peak_f_hz"] / 1e3, ".-", color=_PALETTE[2], lw=_LW, ms=6)
    a2.set_ylabel("ROI peak, RF - LO (kHz)")
    a2.set_xlabel(f"time since start ({tu})")
    if np.any(t2["clip_frac"] > 0):
        b = a2.twinx()
        b.plot(x, t2["clip_frac"], "x", color="tab:red")
        b.set_ylabel("clip fraction", color="tab:red")
    return fig


# --------------------------------------------------------------------------- #
#  event search: steps in the in-band power, bursts in the 1 ms windows
# --------------------------------------------------------------------------- #
def data_gaps(run, min_s=0.5):
    """(t_start, length) in s since start of every hole in the tier-1 record longer than
    ``min_s`` (lost accumulator entries, board restarts)."""
    t = rel_t(run, run["tier1"]["t"])
    dt = run["cfg"]["t_blk_ms"] * 1e-3
    g = np.flatnonzero(np.diff(t) > dt + min_s)
    return t[g] + dt, np.diff(t)[g] - dt


def _cycle_index(run):
    """Attenuator cycle of every tier-1 block (-1 before the first trigger) and the time
    since that cycle's trigger edge."""
    t = rel_t(run, run["tier1"]["t"])
    ta = rel_t(run, run["atten"]["t"])
    k = np.searchsorted(ta, t, "right") - 1
    return k, t - ta[np.clip(k, 0, None)]


def cycle_profile(run, sel=None, bin_s=0.1):
    """Block power vs time since the attenuator trigger, averaged over cycles and normalised
    to its median: the attenuator's own modulation of the in-band power. ``sel``: block mask.
    Returns (bin centres s, profile)."""
    t1 = run["tier1"]
    k, dts = _cycle_index(run)
    m = ((t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0) & (k >= 0)
    if sel is not None:
        m &= sel
    period = run["cfg"]["atten_hold_s"] + run["cfg"]["atten_wave_t_s"][-1]
    edges = np.arange(0, period + 2 * bin_s, bin_s)
    i = np.clip(np.digitize(dts[m], edges) - 1, 0, edges.size - 2)
    n = np.bincount(i, minlength=edges.size - 1)
    s = np.bincount(i, t1["p_mean"][m].astype(float), minlength=edges.size - 1)
    prof = s / np.maximum(n, 1)
    prof[n == 0] = np.nan
    return 0.5 * (edges[1:] + edges[:-1]), prof / np.nanmedian(prof)


def cycle_table(run, min_frac=0.95):
    """One row per attenuator cycle: start time (s), number of good blocks, mean block power
    p_mean, and (with windows loaded) the coherence ratio R = <|<A>_w|^2> w / <|A|^2> (w ticks
    per window): ~1 for noise, > 1 for a response phase-locked to the held drive. ``full``:
    the cycle has >= min_frac of its blocks (no big gap inside)."""
    t1, cfg = run["tier1"], run["cfg"]
    k, _ = _cycle_index(run)
    m = ((t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0) & (k >= 0)
    nc = len(run["atten"]["t"])
    n = np.bincount(k[m], minlength=nc)
    p = np.bincount(k[m], t1["p_mean"][m].astype(float), minlength=nc) / np.maximum(n, 1)
    period = cfg["atten_hold_s"] + cfg["atten_wave_t_s"][-1]
    out = {"t": rel_t(run, run["atten"]["t"]), "n": n, "p_mean": p,
           "full": n >= min_frac * period / (cfg["t_blk_ms"] * 1e-3) * 0.999}
    w = run.get("windows")
    if w and "t" in w:
        ta = run["atten"]["t"]
        kw = np.searchsorted(ta, w["t"] + run["t0"], "right") - 1
        mw = kw >= 0
        nw = np.bincount(kw[mw], minlength=nc)
        pw = np.bincount(kw[mw], w["pw"][mw].astype(float), minlength=nc) / np.maximum(nw, 1)
        out["coh_ratio"] = pw * _window_ticks(run) / np.where(p > 0, p, np.nan)
    return out


def _window_ticks(run):
    st = run["status"].get("chirp", {})
    return int(st.get("trig_w", round(run["cfg"].get("trig_win_ms", 1.0) / run["cfg"]["tick_us"] * 1e3)))


def _steps(x, L, nsig):
    """Steps in series x: median of the next L points minus median of the previous L, in
    units of its robust (MAD) spread; local extremes above nsig, at least L apart."""
    from numpy.lib.stride_tricks import sliding_window_view
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        after = np.nanmedian(sliding_window_view(np.r_[x, np.full(L - 1, np.nan)], L), axis=1)
    before = np.r_[np.full(L, np.nan), after[:-L]]
    d = after - before
    sig = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
    S = d / sig
    idx = np.flatnonzero(np.abs(np.nan_to_num(S)) > nsig)
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= L:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [(g[int(np.nanargmax(np.abs(S[g])))], d, S, sig) for g in groups]


def find_steps(run, L=(3, 10, 30), nsig=6.0, quiet=False):
    """Step changes of the per-attenuator-cycle mean power (one point per ~20 s cycle, so the
    attenuator modulation averages out): for each L (cycles), median of the next L cycles vs
    the previous L, in units of its robust spread; > ``nsig`` counts. Steps found at several
    L are merged (the largest |S| kept, all its L listed). Each step: t (s, the first cycle
    after the step), cycle, step_db, S, L, gap (the largest data gap within +/- L cycles, s;
    0 = none: a step at a gap can be a board restart, not the trap)."""
    ct = cycle_table(run)
    x = np.log(np.where(ct["full"], ct["p_mean"], np.nan))
    gt, gl = data_gaps(run)
    found = []
    for LL in L:
        for i, d, S, sig in _steps(x, LL, nsig):
            found.append({"cycle": int(i), "t": float(ct["t"][i]), "step_db": float(d[i] * 10 / np.log(10)),
                          "S": float(S[i]), "L": [LL], "sigma_db": float(sig * 10 / np.log(10))})
    found.sort(key=lambda r: -abs(r["S"]))
    merged = []
    for r in found:
        for q in merged:
            if abs(q["cycle"] - r["cycle"]) <= max(max(q["L"]), max(r["L"])) and \
                    np.sign(q["step_db"]) == np.sign(r["step_db"]):
                q["L"] = sorted(set(q["L"] + r["L"]))
                break
        else:
            merged.append(r)
    period = ct["t"][1] - ct["t"][0] if ct["t"].size > 1 else 20.0
    for r in merged:
        win = max(r["L"]) * period
        near = np.abs(gt - r["t"]) < win
        r["gap"] = float(gl[near].max()) if near.any() else 0.0
    merged.sort(key=lambda r: r["t"])
    if not quiet:
        print(f"{len(merged)} steps > {nsig:g} sigma in the per-cycle power (L = {list(L)} cycles):")
        for j, r in enumerate(merged):
            print(f"  [{j}] t = {r['t'] / 3600:7.3f} h ({r['t']:8.0f} s)  cycle {r['cycle']:5d}  "
                  f"{r['step_db']:+.2f} dB  S = {r['S']:+.1f}  L = {r['L']}"
                  + (f"  !! {r['gap']:.0f} s data gap nearby" if r["gap"] else ""))
    return merged


def find_bursts(run, bin_s=1.0, thr=7.0, p_cut=1e-4, quiet=False):
    """Short coherent bursts in the 1 ms windows (needs ``load(..., windows=True)``): the
    number of windows with x = |<A>_w|^2 / local expected value (:func:`_window_norm`) >
    ``thr`` in every ``bin_s`` bin, against Poisson with the session-wide exceedance rate.
    Bins with p < ``p_cut`` are returned (t, count, expected, p, max x), with the number
    expected by chance. For pure noise x is exponential with mean 1: P(x > a) = e^-a
    (thr 7 -> 9e-4 per window, about the board's 10 x median floor)."""
    from scipy import stats
    w = run["windows"]
    t = w["t"]
    good = (w["flags"] & (FLAG_AFTER_GAP | FLAG_CLIPPED)) == 0
    snr = np.where(good, w["x"], np.nan)
    rate = np.nanmean(snr > thr)
    e = np.arange(0, np.nanmax(t) + bin_s, bin_s)
    n, _ = np.histogram(t[good], e)
    c, _ = np.histogram(t[good & (snr > thr)], e)
    lam = n * rate
    ok = n >= 0.9 * n.max()
    p = np.where(ok, stats.poisson.sf(c - 1, lam), 1.0)
    order = np.argsort(p)
    hits = []
    for i in order[: np.sum(p < p_cut)]:
        s = (t >= e[i]) & (t < e[i + 1])
        hits.append({"t": float(e[i]), "t1": float(e[i + 1]), "count": int(c[i]), "expected": float(lam[i]),
                     "p": float(p[i]), "snr_max": float(np.nanmax(snr[s]))})
    hits.sort(key=lambda h: h["t"])
    res = {"bin_s": bin_s, "thr": thr, "rate": float(rate), "rate_noise": float(np.exp(-thr)),
           "edges": e, "count": c, "expected": lam, "ok": ok, "p": p, "hits": hits,
           "n_false": float(ok.sum() * p_cut), "p_cut": p_cut,
           "p_min_global": float(p[ok].min() * ok.sum()) if ok.any() else np.nan}
    if not quiet:
        print(f"windows with x > {thr:g}: rate {rate:.3g} per window (pure noise: e^-{thr:g} = {np.exp(-thr):.3g})")
        print(f"{len(hits)} of {ok.sum()} {bin_s:g} s bins with p < {p_cut:g} "
              f"(expected by chance: {res['n_false']:.1f}); smallest p x n_bins = {res['p_min_global']:.2g}")
        for j, h in enumerate(hits[:20]):
            print(f"  [{j}] t = {h['t'] / 3600:7.4f} h ({h['t']:8.1f} s)  {h['count']} windows > {thr:g} "
                  f"(expected {h['expected']:.2f}, p = {h['p']:.2g})  max x {h['snr_max']:.1f}")
    return res


def plot_event_overview(run, steps=None, bursts=None, figsize=(16, 13)):
    """Where the session could hold an event: (1) per-attenuator-cycle mean power (dB) with the
    steps of :func:`find_steps` (green ^ up, red v down, numbered) and the data gaps (grey);
    (2) the coherence ratio per cycle (1 = noise; a drive-locked response is > 1); (3) the
    most significant 1 s window-burst bin per minute (-log10 p), the chance level of the
    p_cut threshold dashed, :func:`find_bursts` hits marked."""
    ct = cycle_table(run)
    tc = ct["t"]
    ts, tu = _time_scale(tc[-1] - tc[0] if tc.size > 1 else 1)
    has_r = "coh_ratio" in ct
    n_ax = 1 + has_r + (bursts is not None)
    fig, axs = plt.subplots(n_ax, 1, figsize=(figsize[0], figsize[1] * n_ax / 3), sharex=True,
                            gridspec_kw={"hspace": 0.08}, squeeze=False)
    axs = axs[:, 0]
    a = axs[0]
    f = ct["full"]
    part = ~f & (ct["n"] > 0)
    a.plot(tc[f] / ts, _db(ct["p_mean"][f]), ".", color=_PALETTE[0], ms=3, label="cycle mean $|A|^2$")
    a.plot(tc[part] / ts, _db(ct["p_mean"][part]), "x", color="0.5", ms=4, label="cycle with a gap")
    gt, gl = data_gaps(run, min_s=2.0)
    for g0, g1 in zip(gt, gl):
        for ax in axs:
            ax.axvspan(g0 / ts, (g0 + max(g1, 30)) / ts, color="0.6", alpha=0.35, lw=0, zorder=0)
    for j, r in enumerate(steps or []):
        up = r["step_db"] > 0
        y0 = _db(ct["p_mean"][r["cycle"]])
        a.annotate(f"{j}", (r["t"] / ts, y0), xytext=(0, 14 if up else -18), textcoords="offset points",
                   ha="center", fontsize=11, color="tab:green" if up else "tab:red")
        a.plot(r["t"] / ts, y0, "^" if up else "v", color="tab:green" if up else "tab:red", ms=10, zorder=5)
    a.set_ylabel("cycle mean (dB counts$^2$)")
    a.set_title(f"RID {run['rid']}: event search ({len(tc)} attenuator cycles, "
                f"{len(steps or [])} power steps, grey = data gaps)")
    a.legend(loc="upper right", fontsize=11)
    i = 1
    if has_r:
        a = axs[i]; i += 1
        a.plot(tc[f] / ts, ct["coh_ratio"][f], ".", color=_PALETTE[4], ms=3)
        a.axhline(1, color="k", ls="--", lw=_LW_REF, zorder=1, label="noise (R = 1)")
        a.set_ylabel("coherence ratio R")
        a.legend(loc="upper right", fontsize=11)
    if bursts is not None:
        a = axs[i]
        e, p, ok = bursts["edges"], bursts["p"], bursts["ok"]
        lp = -np.log10(np.where(ok, np.maximum(p, 1e-300), 1.0))
        k = int(round(60 / bursts["bin_s"]))
        n = (lp.size // k) * k
        mx = lp[:n].reshape(-1, k).max(1)
        a.plot(e[:n:k] / ts, mx, "-", color=_PALETTE[3], lw=_LW, label="max per minute")
        a.axhline(-np.log10(bursts["p_cut"]), color="k", ls="--", lw=_LW_REF, zorder=1,
                  label=f"p_cut = {bursts['p_cut']:g}")
        a.axhline(np.log10(ok.sum()), color="tab:red", ls=":", lw=1.5, label="1 false hit per session")
        for h in bursts["hits"]:
            a.plot(h["t"] / ts, -np.log10(h["p"]), "o", mfc="none", mec="tab:red", ms=8)
        a.set_ylabel(f"-log$_{{10}}$ p (x > {bursts['thr']:g})")
        a.legend(loc="upper right", fontsize=11, ncol=3)
    axs[-1].set_xlabel(f"time since start ({tu})")
    return fig


def plot_noise_stats(run, bursts, figsize=(16, 5.5)):
    """Is the 1 ms coherent detector consistent with pure noise? Left: the survival function
    of the normalised window power x against e^-x (noise, black dashed). Right: the number of
    x > thr windows per bin against Poisson with the session-wide rate (black dashed)."""
    from scipy import stats
    w = run["windows"]
    snr = w["x"][np.isfinite(w["x"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize)
    x = np.linspace(0, max(20, np.nanmax(snr) * 1.05), 400)
    srt = np.sort(snr)
    sf = 1 - np.searchsorted(srt, x, "right") / srt.size
    a1.semilogy(x, np.exp(-x) * srt.size, "k--", lw=_LW_REF, zorder=1, label="noise: $N\\,e^{-x}$")
    a1.semilogy(x, sf * srt.size, color=_PALETTE[0], lw=_LW * 1.5, label=f"data ({srt.size:.3g} windows)")
    a1.set_ylim(0.3, srt.size * 2)
    a1.set_xlabel("x = $|\\langle A\\rangle_w|^2$ / local mean")
    a1.set_ylabel("windows above x")
    a1.legend()
    c, ok = bursts["count"][bursts["ok"]], bursts["ok"]
    lam = np.mean(bursts["expected"][ok])
    k = np.arange(0, max(c.max(), 6) + 2)
    h = np.bincount(c, minlength=k.size)[:k.size]
    a2.semilogy(k, np.maximum(h, 0.1), "o", color=_PALETTE[0], ms=8, label="data")
    a2.semilogy(k, stats.poisson.pmf(k, lam) * c.size, "k--", lw=_LW_REF, zorder=1,
                label=f"Poisson, $\\lambda$ = {lam:.2f}")
    a2.set_ylim(0.3, c.size * 2)
    a2.set_xlabel(f"windows with x > {bursts['thr']:g} per {bursts['bin_s']:g} s")
    a2.set_ylabel("bins")
    a2.legend()
    fig.suptitle(f"RID {run['rid']}: 1 ms coherent detector vs noise", fontsize=14)
    fig.tight_layout()
    return fig


def plot_step(run, step, pad_s=900, bin_s=1.0, figsize=(16, 11)):
    """Zoom on one power step: (top) block power in ``bin_s`` bins divided by the attenuator
    profile (so the 20 s modulation is gone), with the per-cycle means as steps; (middle) the
    1 ms window coherent SNR, mean per bin (if windows are loaded); (bottom left) V_ctrl;
    (bottom right) the attenuator profile in the 10 cycles before vs after the step: a
    trapped electron would change how the power depends on V_ctrl (f_sec), a gain change
    would just shift the whole curve."""
    t1 = run["tier1"]
    t = rel_t(run, t1["t"])
    t_st = step["t"]
    lo, hi = t_st - pad_s, t_st + pad_s
    m = (t >= lo) & (t <= hi) & ((t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0)
    k, dts = _cycle_index(run)
    xb, prof = cycle_profile(run)
    pr = np.interp(dts, xb, prof)
    e = np.arange(lo, hi + bin_s, bin_s)
    n, _ = np.histogram(t[m], e)
    s, _ = np.histogram(t[m], e, weights=(t1["p_mean"][m] / pr[m]))
    yb = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    ct = cycle_table(run)
    sc = (ct["t"] >= lo - 25) & (ct["t"] <= hi)
    has_w = bool(run.get("windows")) and "t" in run["windows"]

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.4, 1.6], width_ratios=[2.2, 1], hspace=0.3)
    a = fig.add_subplot(gs[0, :])
    x = 0.5 * (e[1:] + e[:-1]) - t_st
    ref = np.nanmedian(yb[x < 0])
    a.plot(x, _db(yb / ref), color=_PALETTE[0], lw=_LW * 0.8, label=f"{bin_s:g} s bins / attenuator profile")
    cdb = _db(ct["p_mean"][sc] / np.nanmedian(ct["p_mean"][sc & (ct["t"] < t_st)]))
    a.step(ct["t"][sc] - t_st, cdb, where="post", color="k", lw=_LW_REF * 0.8, label="cycle means")
    a.axvline(0, color="tab:red", ls="--", lw=1.3)
    for g0, g1 in zip(*data_gaps(run)):
        if lo <= g0 <= hi:
            a.axvspan(g0 - t_st, g0 + g1 - t_st, color="0.6", alpha=0.4, lw=0)
    a.set_ylabel("power (dB, re before)")
    a.set_xlabel(f"time from the step (s); step at t = {t_st / 3600:.3f} h")
    what = step.get("kind", "step")
    unit = f"{step['bin_s']:g} s bins" if "bin_s" in step else "cycles"
    a.set_title(f"RID {run['rid']}: {what} {step['step_db']:+.2f} dB at {t_st:.0f} s "
                f"(S = {step['S']:+.1f}, L = {step['L']} {unit})")
    a.legend(loc="upper left", fontsize=11)
    a2 = fig.add_subplot(gs[1, :], sharex=a)
    if has_w:
        w = run["windows"]
        sw = (w["t"] >= lo) & (w["t"] <= hi)
        nw, _ = np.histogram(w["t"][sw], e)
        sw_, _ = np.histogram(w["t"][sw], e, weights=np.nan_to_num(w["pw"][sw] * _window_ticks(run)))
        cw = sw_ / np.maximum(nw, 1)
        sr, _ = np.histogram(t[m], e, weights=t1["p_mean"][m].astype(float))   # raw block power
        a2.plot(x, cw / np.where(sr > 0, sr / np.maximum(n, 1), np.nan),
                color=_PALETTE[4], lw=_LW * 0.8, label="coherence ratio R per bin")
        a2.axhline(1.0, color="k", ls="--", lw=_LW_REF, zorder=1, label="noise (R = 1)")
        a2.set_ylabel("R")
        a2.legend(loc="upper left", fontsize=11)
    a2.axvline(0, color="tab:red", ls="--", lw=1.3)
    a3 = fig.add_subplot(gs[2, 0], sharex=a)
    mv = (t >= lo) & (t <= hi)
    tb, vb, _, _ = _bin_minmax(t[mv] - t_st, t1["v_ctrl"][mv].astype(float), 4000)
    a3.plot(tb, vb, color="k", lw=_LW * 0.6)
    a3.set_ylabel("$V_{ctrl}$ (V)")
    a3.set_xlabel("time from the step (s)")
    a4 = fig.add_subplot(gs[2, 1])
    c0 = step.get("cycle")
    if c0 is None:
        c0 = int(np.searchsorted(rel_t(run, run["atten"]["t"]), t_st, "right") - 1)
    for sel, c, lab in (((k >= c0 - 10) & (k < c0), _PALETTE[0], "10 cycles before"),
                        ((k >= c0) & (k < c0 + 10), _PALETTE[1], "10 cycles after")):
        xb2, pb = cycle_profile(run, sel=sel, bin_s=0.2)
        a4.plot(xb2, pb, color=c, lw=_LW, label=lab)
    a4.plot(xb, prof, "k--", lw=_LW_REF * 0.7, zorder=1, label="whole session")
    a4.set_xlabel("time since attenuator trigger (s)")
    a4.set_ylabel("power / median")
    a4.legend(fontsize=10)
    return fig


def plot_burst(run, burst, pad_s=2.0, figsize=(16, 7)):
    """Zoom on one window burst: every 1 ms window's coherent SNR (points; the find_bursts
    threshold red dotted; noise median 1 black dashed) and the tier-1 block power / floor."""
    w, t1 = run["windows"], run["tier1"]
    lo, hi = burst["t"] - pad_s, burst["t1"] + pad_s
    sw = (w["t"] >= lo) & (w["t"] <= hi)
    t = rel_t(run, t1["t"])
    mb = (t >= lo) & (t <= hi)
    fig, (a, b) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a.plot(w["t"][sw] - burst["t"], w["x"][sw], ".", color=_PALETTE[4], ms=4)
    a.axhline(1.0, color="k", ls="--", lw=_LW_REF, zorder=1, label="noise mean")
    a.axhline(burst.get("thr", 7.0), color="tab:red", ls=":", lw=1.5, label="burst threshold")
    a.axvspan(0, burst["t1"] - burst["t"], color="tab:red", alpha=0.08, lw=0)
    a.set_yscale("log")
    a.set_ylabel("window x (1 ms, / local mean)")
    a.set_title(f"RID {run['rid']}: {burst['count']} windows > threshold in {burst['t1'] - burst['t']:g} s "
                f"at t = {burst['t']:.1f} s (expected {burst['expected']:.2f}, p = {burst['p']:.2g})")
    a.legend(fontsize=11)
    te = t[mb] - burst["t"]
    b.step(te, _db(t1["p_mean"][mb] / t1["floor"][mb]), where="post", color=_PALETTE[0], lw=_LW)
    b.axhline(0, color="k", ls="--", lw=_LW_REF, zorder=1)
    b.set_ylabel("block power / floor (dB)")
    b.set_xlabel("time from the bin start (s)")
    return fig


def residual_series(run, bin_s=1.0):
    """Block power in ``bin_s`` bins divided by the session's attenuator profile
    (:func:`cycle_profile`), so the 20 s modulation is gone. Returns (bin start s, residual
    power, blocks per bin); bins with < half their blocks are NaN."""
    t1, cfg = run["tier1"], run["cfg"]
    t = rel_t(run, t1["t"])
    k, dts = _cycle_index(run)
    xb, prof = cycle_profile(run)
    pr = np.where(k >= 0, np.interp(dts, xb, np.nan_to_num(prof, nan=1.0)), 1.0)
    m = (t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0
    e = np.arange(0, t[-1] + 2 * bin_s, bin_s)
    n, _ = np.histogram(t[m], e)
    s, _ = np.histogram(t[m], e, weights=t1["p_mean"][m] / pr[m])
    r = np.where(n >= 0.5 * bin_s / (cfg["t_blk_ms"] * 1e-3), s / np.maximum(n, 1), np.nan)
    return e[:-1], r, n


def find_jumps(run, bin_s=1.0, L=5, nsig=15.0, persist_s=120.0, min_db=0.5, pair_s=90.0,
               quiet=False):
    """Abrupt jumps of the in-band power (attenuator profile removed, :func:`residual_series`):
    median of the next L bins minus the previous L, in units of its robust spread; > ``nsig``
    and > ``min_db`` counts. Each jump also gets ``persist_db``: the median level from L bins
    to persist_s after the jump minus the persist_s before it - an electron entering should
    leave the level raised (persist_db > 0 on an up jump), a transient will not.
    ``kind``: "hump" / "dip" when a jump of the other sign at least half as large follows
    within ``pair_s`` (``dur_s`` = their separation; the closing jump is dropped from the
    list), else "step up" / "step down" when the level stays (|persist_db| >= half the jump,
    same sign), else "up" / "down". Returns dicts (t, step_db, S, persist_db, kind, dur_s,
    gap), sorted by time."""
    tb, r, _ = residual_series(run, bin_s)
    x = np.log(r)
    gt, gl = data_gaps(run)
    out = []
    P_ = int(round(persist_s / bin_s))
    for i, d, S, sig in _steps(x, L, nsig):
        db = d[i] * 10 / np.log(10)
        if abs(db) < min_db:
            continue
        import warnings
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN across a data gap
            after = np.nanmedian(x[i + L:i + P_]) if i + L < x.size else np.nan
            before = np.nanmedian(x[max(0, i - P_):i])
        near = np.abs(gt - tb[i]) < max(persist_s, L * bin_s)
        out.append({"t": float(tb[i]), "step_db": float(db), "S": float(S[i]),
                    "persist_db": float((after - before) * 10 / np.log(10)),
                    "gap": float(gl[near].max()) if near.any() else 0.0, "L": [L], "bin_s": bin_s})
    out.sort(key=lambda r_: r_["t"])
    closing = set()
    for j, q in enumerate(out):
        if j in closing:
            continue
        q["kind"], q["dur_s"] = None, 0.0
        for jj in range(j + 1, len(out)):
            o = out[jj]
            if o["t"] - q["t"] > pair_s:
                break
            if np.sign(o["step_db"]) != np.sign(q["step_db"]) and abs(o["step_db"]) >= 0.5 * abs(q["step_db"]):
                q["kind"] = "hump" if q["step_db"] > 0 else "dip"
                q["dur_s"] = o["t"] - q["t"]
                closing.add(jj)
                break
        if q["kind"] is None:
            stays = np.sign(q["persist_db"]) == np.sign(q["step_db"]) and abs(q["persist_db"]) >= 0.5 * abs(q["step_db"])
            q["kind"] = ("step " if stays else "") + ("up" if q["step_db"] > 0 else "down")
    out = [q for j, q in enumerate(out) if j not in closing]
    if not quiet:
        print(f"{len(out)} jumps > {nsig:g} sigma and > {min_db:g} dB in {bin_s:g} s bins "
              f"(L = {L} bins, attenuator profile removed; closing jumps of humps/dips merged):")
        for j, q in enumerate(out):
            dur = f" {q['dur_s']:4.0f} s" if q["dur_s"] else "      "
            print(f"  [{j:2d}] t = {q['t'] / 3600:7.4f} h ({q['t']:7.0f} s)  {q['kind']:>9}{dur}  "
                  f"{q['step_db']:+.2f} dB  S = {q['S']:+5.1f}  level after vs before {q['persist_db']:+.2f} dB"
                  + (f"  !! {q['gap']:.0f} s data gap nearby" if q["gap"] else ""))
    return out


def plot_jumps_overview(run, jumps, bin_s=1.0, activity_s=300.0, figsize=(16, 9)):
    """The whole session in ``bin_s`` bins with the attenuator profile removed (dB re the
    session median; min/max band when binned for display), every :func:`find_jumps` jump
    numbered (green: up / hump, red: down / dip; filled triangles: lasting steps), and below
    the activity: the robust spread of the residual in ``activity_s`` windows."""
    tb, r, _ = residual_series(run, bin_s)
    y = _db(r / np.nanmedian(r))
    ts, tu = _time_scale(tb[-1])
    fig, (a, b) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                               gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.06})
    ok = np.isfinite(y)
    xb, ym, ylo, yhi = _bin_minmax(tb[ok], y[ok], 6000)
    a.fill_between(xb / ts, ylo, yhi, color=_PALETTE[0], alpha=0.3, lw=0)
    a.plot(xb / ts, ym, color=_PALETTE[0], lw=_LW * 0.7, label=f"{bin_s:g} s bins / attenuator profile")
    a.axhline(0, color="k", ls="--", lw=_LW_REF, zorder=1)
    for g0, g1 in zip(*data_gaps(run, min_s=2.0)):
        for ax in (a, b):
            ax.axvspan(g0 / ts, (g0 + max(g1, 30)) / ts, color="0.6", alpha=0.35, lw=0, zorder=0)
    for j, q in enumerate(jumps):
        up = q["step_db"] > 0
        c = "tab:green" if up else "tab:red"
        i = int(np.clip(np.searchsorted(tb, q["t"]) + 2, 0, y.size - 1))
        filled = q["kind"].startswith("step")
        a.plot(q["t"] / ts, y[i], "^" if up else "v", ms=9, color=c, mfc=c if filled else "none", zorder=5)
        a.annotate(str(j), (q["t"] / ts, y[i]), xytext=(0, 10 if up else -16), textcoords="offset points",
                   ha="center", fontsize=9, color=c)
    a.set_ylabel("power re median (dB)")
    a.set_title(f"RID {run['rid']}: in-band power, attenuator modulation removed; {len(jumps)} jumps "
                f"(filled = lasting step, open = hump/dip or transient)")
    a.legend(loc="upper right", fontsize=11)
    k = int(round(activity_s / bin_s))
    n = (y.size // k) * k
    yy = y[:n].reshape(-1, k)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            spread = 1.4826 * np.nanmedian(np.abs(np.diff(yy, axis=1)), axis=1) / np.sqrt(2)
            rng = np.nanpercentile(yy, 95, axis=1) - np.nanpercentile(yy, 5, axis=1)
    xa = (np.arange(spread.size) + 0.5) * activity_s
    b.plot(xa / ts, rng, color=_PALETTE[3], lw=_LW, label=f"5-95 % range per {activity_s / 60:g} min")
    b.plot(xa / ts, spread, color="k", ls="--", lw=_LW_REF * 0.7, label="bin-to-bin noise")
    b.set_ylabel("dB")
    b.set_xlabel(f"time since start ({tu})")
    b.legend(loc="upper right", fontsize=11)
    return fig


def _block_profile(run):
    """The attenuator profile (:func:`cycle_profile`) evaluated at every tier-1 block."""
    k, dts = _cycle_index(run)
    xb, prof = cycle_profile(run)
    return np.where(k >= 0, np.interp(dts, xb, np.nan_to_num(prof, nan=1.0)), 1.0)


def plot_events_power(run, events, pad_s=180.0, remove_atten=False, bin_s=1.0, labels=None,
                      show_phase=True, figsize=None):
    """Power vs time around each event time (s since start), one row per event, each with its
    own y axis. Thin: every 10 ms block; bold: ``bin_s`` means; red dashed: the event.
    ``remove_atten=False``: absolute block power (dB counts^2) with V_ctrl on the right axis,
    so the attenuator's own ~20 s modulation is visible. ``remove_atten=True``: every block
    divided by the session's attenuator profile (:func:`cycle_profile`), in dB re the median
    of the ``pad_s`` before the event. Data gaps grey. ``events``: times or find_jumps dicts.

    ``show_phase``: a second column with the phase of the coherent mean <A> = <I> + i<Q>
    (RF sense, / pi) on the same time axis: every 10 ms block (dots) and the phase of the
    ``bin_s`` sum of <A> (bold). Noise gives a phase spread uniformly over -1..1; a response
    locked to the held drive would sit at one phase from the event on."""
    t1 = run["tier1"]
    t = rel_t(run, t1["t"])
    good = (t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0
    p = t1["p_mean"].astype(float)
    if remove_atten:
        p = p / _block_profile(run)
    times = [e["t"] if isinstance(e, dict) else float(e) for e in events]
    n = len(times)
    ncol = 2 if show_phase else 1
    fig, axg = plt.subplots(n, ncol, figsize=figsize or (16 + 7 * show_phase, 3.6 * n), squeeze=False,
                            gridspec_kw={"width_ratios": [2.3, 1][:ncol]})
    axs = axg[:, 0]
    gt, gl = data_gaps(run)
    A = (t1["i_mean"].astype(float) + 1j * t1["q_mean"].astype(float))
    if run["sideband"] < 0:
        A = np.conj(A)
    for i, (ax, t_ev) in enumerate(zip(axs, times)):
        m = good & (t >= t_ev - pad_s) & (t <= t_ev + pad_s)
        x = t[m] - t_ev
        ref = np.median(p[m & (t < t_ev)]) if remove_atten else 1.0
        y = _db(p[m] / ref)
        ax.plot(x, y, color=_PALETTE[0], lw=0.4, alpha=0.35, label="10 ms blocks")
        e = np.arange(-pad_s, pad_s + bin_s, bin_s)
        nb, _ = np.histogram(x, e)
        sb, _ = np.histogram(x, e, weights=p[m] / ref)
        yb = np.where(nb > 0, sb / np.maximum(nb, 1), np.nan)
        ax.plot(0.5 * (e[1:] + e[:-1]), _db(yb), color=_PALETTE[0], lw=_LW * 1.5, label=f"{bin_s:g} s mean")
        if remove_atten:
            ax.axhline(0, color="k", ls="--", lw=_LW_REF, zorder=1, label="median before")
        ax.axvline(0, color="tab:red", ls="--", lw=1.3)
        for g0, g1 in zip(gt, gl):
            if t_ev - pad_s <= g0 + g1 and g0 <= t_ev + pad_s:
                ax.axvspan(g0 - t_ev, g0 + g1 - t_ev, color="0.6", alpha=0.4, lw=0)
        lo, hi = np.nanpercentile(_db(yb), [0.5, 99.5])
        yl = np.nanpercentile(y, [0.2, 99.8])
        ax.set_ylim(min(lo, yl[0]) - 0.2, max(hi, yl[1]) + 0.2)
        if not remove_atten:
            b = ax.twinx()
            mv = (t >= t_ev - pad_s) & (t <= t_ev + pad_s)
            b.plot(t[mv] - t_ev, t1["v_ctrl"][mv], color="0.45", lw=0.8)
            b.set_ylabel("$V_{ctrl}$ (V)", color="0.45", fontsize=12)
            b.set_ylim(np.nanmin(t1["v_ctrl"][mv]) - 0.3, np.nanmax(t1["v_ctrl"][mv]) * 2.2)  # keep it low
        lab = labels[i] if labels else f"t = {t_ev:.0f} s ({t_ev / 3600:.3f} h)"
        ax.set_title(lab, fontsize=13)
        ax.set_ylabel("dB re before" if remove_atten else "power (dB counts$^2$)", fontsize=12)
        ax.set_xlim(-pad_s, pad_s)
        if i == 0:
            ax.legend(loc="upper left", fontsize=10, ncol=3)
        if show_phase:
            ap = axg[i, 1]
            ap.plot(x, np.angle(A[m]) / np.pi, ".", color=_PALETTE[4], ms=1.5, alpha=0.35, label="10 ms block")
            zr, _ = np.histogram(x, e, weights=A[m].real)
            zi, _ = np.histogram(x, e, weights=A[m].imag)
            zb = np.where(nb > 0, zr + 1j * zi, np.nan)
            ap.plot(0.5 * (e[1:] + e[:-1]), np.angle(zb) / np.pi, "o", color=_PALETTE[4], ms=3.5,
                    label=f"{bin_s:g} s sum")
            ap.axvline(0, color="tab:red", ls="--", lw=1.3)
            ap.set_ylim(-1.05, 1.05)
            ap.set_xlim(-pad_s, pad_s)
            ap.set_yticks([-1, -0.5, 0, 0.5, 1])
            ap.set_ylabel(r"phase / $\pi$", fontsize=12)
            ap.set_title(r"phase of $\langle A\rangle$", fontsize=13)
            if i == 0:
                ap.legend(loc="upper left", fontsize=9, ncol=2, markerscale=2)
    axs[-1].set_xlabel("time from the event (s)")
    if show_phase:
        axg[-1, 1].set_xlabel("time from the event (s)")
    fig.suptitle(f"RID {run['rid']}: in-band power at $f_p/2$ = {run['lo_mhz']:.3f} MHz, "
                 + ("attenuator profile removed" if remove_atten else "as measured (attenuator modulation in)"),
                 fontsize=14)
    fig.tight_layout()
    return fig


def ddr4_records(run, tlim=None):
    """DDR4 IQ saved by the session: periodic tier-2 records (``run["tier2"]``) and triggered
    raw records (``run["records"]`` + rec_<index>.npz in the session directories). Returns a
    list of (kind, t s since start, path or index) inside ``tlim``."""
    out = []
    t2 = run.get("tier2", {})
    for j, tt in enumerate(rel_t(run, t2.get("t", []))):
        out.append(("tier2", float(tt), j))
    rec = run.get("records", {})
    dirs = [run["dir"]] + [os.path.join(os.path.dirname(run["dir"]), s) for s in run["session_ids"][1:]]
    idx = np.asarray(rec["index"], int) if "index" in rec else np.arange(len(rec.get("t", [])))
    # each board session numbers its records from 0 in its own directory: a new session
    # starts wherever the index fails to increase
    ses = np.r_[0, np.cumsum(np.diff(idx) <= 0)] if idx.size else idx
    for j, tt in enumerate(rel_t(run, rec.get("t", []))):
        f = os.path.join(dirs[ses[j]], "rec_%05d.npz" % idx[j]) if ses[j] < len(dirs) else None
        out.append(("raw", float(tt), f if f and os.path.exists(f) else None))
    if tlim is not None:
        out = [o for o in out if tlim[0] <= o[1] <= tlim[1]]
    return out


# --------------------------------------------------------------------------- #
#  triggered raw DDR4 records: spectra and the drive-tracking demodulation
# --------------------------------------------------------------------------- #
def raw_iq(path):
    """(z, fs, meta) of one triggered raw record rec_<index>.npz: complex64 baseband at the
    full DDC rate around the readout LO (record frequencies; RF = LO - f_rec)."""
    d = np.load(path)
    iq = d["iq"]
    z = np.empty(iq.shape[0], dtype=np.complex64)      # no complex128 temporary
    z.real = iq[:, 0]
    z.imag = iq[:, 1]
    return z, float(d["fs_hz"]), json.loads(str(d["meta_json"]))


def _raw_channel(z, fs, f_rec_hz, dec=128):
    """``z`` mixed so that record frequency ``f_rec_hz`` sits at 0, low-passed and decimated
    by ``dec`` (8 x dec/8, FIR). With dec = 128: 4.32 MS/s, +/-2.16 MHz."""
    from scipy import signal
    n = np.arange(z.size)
    y = z * np.exp(-2j * np.pi * (f_rec_hz / fs) * n).astype(np.complex64)
    return signal.decimate(signal.decimate(y, 8, ftype="fir"), dec // 8, ftype="fir"), fs / dec


def raw_spectra(run, records=None, band_bins=4096, dec=128, zoom_nperseg=4096, track_us=100.0,
                ctrl_khz=(20, -20, 30, -30, 40, -40, 50, -50), notch_mhz=(), quiet=False):
    """Spectra of every triggered raw record (or the ``records`` subset of
    :func:`ddr4_records` indices). Each record covers one drive sweep: f_p runs the triangle
    f_p_hold -> f_p_hold - span -> f_p_hold over the record, so f_p/2 sweeps LO -> LO - span/2
    -> LO. Per record:

    * ``band``: full-band PSD (``band_bins`` Hann bins, mean over the record), axis ``band_rf``;
    * ``zoom``: Welch PSD of the f_p/2 channel (LO +/- fs/(2 dec), ``zoom_nperseg`` bins,
      ~1 kHz), axis ``zoom_rf``;
    * ``track``: the drive-tracking demodulation. The drive phase psi(t) is read off the
      drive leakage at f_p (40-50 dB above the noise), the f_p/2 channel is multiplied by
      exp(-i psi / 2), so anything at exactly f_p(t)/2 lands at DC, and averaged in
      ``track_us`` bins (~1 / track_us bandwidth, following the sweep). ``track`` is that
      complex mean, ``track_x`` = |mean|^2 / its noise expectation, exponential with mean 1
      for noise. The expectation comes from off-track controls: the same demodulation shifted
      by ``ctrl_khz`` (RF), which follow the same sweep through the local noise spectrum
      (median over the controls / ln 2). ``track_ctrl_x``: the first control on the same
      scale, i.e. what x looks like without any drive locking. ``notch_mhz``: fixed tones (RF)
      fitted (frequency refined per record) and subtracted from the f_p/2 channel before the
      tracking (the spectra are left as they are); a swept, drive-locked response hardly
      projects on a fixed tone over the 20 ms record, so it survives the notch. ``track_fh`` is the measured f_p/2 (RF, MHz) of each bin, ``track_t``
      the bin centre (ms).

    Plus ``t`` (s since start), ``path``, ``snr`` (the detector trigger's snr) per record.
    ~3 s per record."""
    recs = [r for r in ddr4_records(run) if r[0] == "raw" and r[2]]
    if records is not None:
        recs = [recs[j] for j in np.atleast_1d(records)]
    lo = run["lo_mhz"] * 1e6
    sb = run["sideband"]
    f_hold = float(run["cfg"].get("f_p_hold_mhz", 2 * run["lo_mhz"])) * 1e6
    ev_t = rel_t(run, run["events"].get("t", []))
    ev_snr = np.asarray(run["events"].get("snr", []), float)
    out = {k: [] for k in ("t", "path", "snr", "band", "zoom", "track", "track_x", "track_ctrl_x",
                            "track_fh")}
    w = np.hanning(band_bins).astype(np.float32)
    for i, (_, tt, path) in enumerate(recs):
        z, fs, meta = raw_iq(path)
        m = z.size // band_bins
        out["band"].append(np.fft.fftshift(np.mean(np.abs(np.fft.fft(
            z[:m * band_bins].reshape(m, band_bins) * w, axis=1)) ** 2, 0)).astype(np.float32))
        yh, fsd = _raw_channel(z, fs, 0.0, dec)                          # f_p/2 channel, LO at 0
        yp, _ = _raw_channel(z, fs, sb * (f_hold - lo), dec)             # drive channel, f_p_hold at 0
        del z
        from scipy import signal
        fz, pz = signal.welch(yh, fsd, nperseg=zoom_nperseg, return_onesided=False)
        out["zoom"].append(np.fft.fftshift(pz).astype(np.float32))
        psi = np.unwrap(np.angle(yp))
        if len(notch_mhz):
            yh = _remove_tones(yh, fsd, [sb * (f - run["lo_mhz"]) * 1e6 for f in notch_mhz])
        tr = yh * np.exp(-0.5j * psi)
        k = max(1, int(round(track_us * 1e-6 * fsd)))
        nb = tr.size // k
        tt_d = np.arange(nb * k) / fsd

        def _bins(df_hz):
            return (tr[:nb * k] * np.exp(-2j * np.pi * df_hz * tt_d)).reshape(nb, k).mean(1)

        mean = _bins(0.0)
        ctrl = np.abs(np.array([_bins(sb * d * 1e3) for d in ctrl_khz])) ** 2
        # noise expectation per bin: the median of the off-track controls / ln 2 (median of an
        # exponential), robust to a fixed tone crossing one of them
        ref = np.median(ctrl, 0) / np.log(2)
        out["track"].append(mean.astype(np.complex64))
        out["track_x"].append((np.abs(mean) ** 2 / ref).astype(np.float32))
        out["track_ctrl_x"].append((ctrl[0] / ref).astype(np.float32))
        # measured drive offset per bin: the mean slope of psi. The drive channel sees
        # f_p - f_p_hold at sb * (f_p - f_p_hold) in record sense
        dpsi = (psi[(np.arange(nb) + 1) * k - 1] - psi[np.arange(nb) * k]) / ((k - 1) / fsd)
        out["track_fh"].append(((f_hold + sb * dpsi / (2 * np.pi)) / 2e6).astype(np.float32))
        j = int(np.argmin(np.abs(ev_t - tt))) if ev_t.size else None
        out["snr"].append(ev_snr[j] if j is not None and abs(ev_t[j] - tt) < 0.1 else np.nan)
        out["t"].append(tt)
        out["path"].append(path)
        if not quiet:
            print(f"\r  record {i + 1}/{len(recs)}", end="")
    if not quiet:
        print()
    for key in out:
        if key != "path":
            out[key] = np.asarray(out[key])
    out["band_rf"] = run["lo_mhz"] + sb * np.fft.fftshift(np.fft.fftfreq(band_bins, 1 / fs)) / 1e6
    out["zoom_rf"] = run["lo_mhz"] + sb * np.fft.fftshift(fz) / 1e6
    out["track_t"] = (np.arange(out["track_x"].shape[1]) + 0.5) * k / fsd * 1e3
    out["fs"], out["fsd"], out["track_us"] = fs, fsd, k / fsd * 1e6
    out["f_hold_mhz"], out["span_mhz"] = f_hold / 1e6, run["meta"]["chirp"]["span_khz"] / 1e3
    return out


def _remove_tones(y, fs, f_hz, search_hz=1000.0, step_hz=10.0):
    """``y`` minus a least-squares sinusoid at each of ``f_hz`` (record frequencies), each
    frequency refined to the strongest projection within +/- ``search_hz``."""
    y = y.copy()
    n = np.arange(y.size)
    for f0 in f_hz:
        grid = f0 + np.arange(-search_hz, search_hz + step_hz / 2, step_hz)
        proj = [np.abs(np.vdot(np.exp(2j * np.pi * (f / fs) * n), y)) for f in grid]
        e = np.exp(2j * np.pi * (grid[int(np.argmax(proj))] / fs) * n).astype(np.complex64)
        y -= e * (np.vdot(e, y) / y.size)
    return y


def find_lines(rs, which="zoom", nsig=8.0, smooth_bins=101):
    """Narrow lines in the median spectrum over records (``which`` = "zoom" or "band"):
    bins more than ``nsig`` robust sigma above a running median of ``smooth_bins``, merged
    to one per peak. Returns (rf MHz, dB above the local level, fraction of records in which
    that bin is > 3 dB above the local level) sorted by height."""
    from scipy.ndimage import median_filter
    p = rs[which]
    rf = rs[which + "_rf"]
    med = np.median(p, axis=0)
    base = median_filter(med, smooth_bins, mode="nearest")
    r = np.log(med / base)
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    hit = np.flatnonzero(r > nsig * s)
    peaks = []
    for g in np.split(hit, np.flatnonzero(np.diff(hit) > 2) + 1) if hit.size else []:
        i = g[np.argmax(r[g])]
        frac = np.mean(p[:, i] / base[i] > 10 ** 0.3)
        peaks.append((float(rf[i]), float(10 * np.log10(med[i] / base[i])), float(frac)))
    return sorted(peaks, key=lambda q: -q[1])


def plot_raw_band(rs, vlim_db=2.0, figsize=(16, 10)):
    """(top) full-band PSD of the raw records: median over records (black) and the min-max
    envelope; the drive sweep (f_p) and the f_p/2 sweep shaded; (bottom) every record's PSD
    / the median as a waterfall (record vs RF), so anything present in only some records
    stands out."""
    rf, p = rs["band_rf"], rs["band"]
    o = np.argsort(rf)
    med = np.median(p, axis=0)
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    a = axs[0]
    a.fill_between(rf[o], _db(p.min(0))[o], _db(p.max(0))[o], color=_PALETTE[0], alpha=0.3, lw=0,
                   label="min-max over records")
    a.plot(rf[o], _db(med)[o], "k", lw=_LW, label=f"median of {p.shape[0]} records")
    _shade_sweeps(a, rs)
    a.set_ylabel("PSD (dB counts$^2$ / bin)")
    a.legend(fontsize=10, loc="upper left")
    a.set_title(f"raw records: full band, {np.abs(rf[1] - rf[0]) * 1e3:.0f} kHz bins", fontsize=13)
    a = axs[1]
    im = a.pcolormesh(rf[o], np.arange(p.shape[0]), _db(p / med)[:, o], shading="nearest",
                      cmap="RdBu_r", vmin=-vlim_db, vmax=vlim_db, rasterized=True)
    a.set_xlabel("RF (MHz)")
    a.set_ylabel("record #")
    _label_records(a, rs)
    fig.colorbar(im, ax=list(axs), pad=0.06, fraction=0.03, label="dB re median (waterfall)")
    return fig


def _shade_sweeps(a, rs):
    fh, sp = rs["f_hold_mhz"], rs["span_mhz"]
    a.axvspan(fh - sp, fh, color="tab:red", alpha=0.12, lw=0, label="$f_p$ sweep")
    a.axvspan(fh / 2 - sp / 2, fh / 2, color="tab:green", alpha=0.15, lw=0, label="$f_p/2$ sweep")


def _label_records(a, rs, n=8):
    ticks = np.linspace(0, len(rs["t"]) - 1, min(n, len(rs["t"]))).astype(int)
    b = a.secondary_yaxis("right")
    b.set_yticks(ticks)
    b.set_yticklabels([f"{rs['t'][j] / 3600:.2f} h" for j in ticks], fontsize=10)


def plot_raw_zoom(rs, half_khz=500.0, vlim_db=6.0, figsize=(16, 10)):
    """The f_p/2 channel (~1 kHz Welch bins), RF - LO within +/- ``half_khz``: median over
    records with the min-max envelope and the f_p/2 sweep shaded (top); every record / the
    median as a waterfall (bottom). A drive-locked response sweeps with f_p/2 and so is
    smeared over the shaded range; a fixed line is a tone that is there independently of the
    drive."""
    lo = rs["f_hold_mhz"] / 2
    f = (rs["zoom_rf"] - lo) * 1e3
    o = np.argsort(f)
    o = o[np.abs(f[o]) <= half_khz]
    p = rs["zoom"]
    med = np.median(p, axis=0)
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    a = axs[0]
    a.fill_between(f[o], _db(p.min(0))[o], _db(p.max(0))[o], color=_PALETTE[0], alpha=0.3, lw=0,
                   label="min-max over records")
    a.plot(f[o], _db(med)[o], "k", lw=_LW, label=f"median of {p.shape[0]} records")
    a.axvspan(-rs["span_mhz"] / 2 * 1e3, 0, color="tab:green", alpha=0.15, lw=0, label="$f_p/2$ sweep")
    a.set_ylabel("PSD (dB counts$^2$/Hz)")
    a.legend(fontsize=10, loc="upper left")
    a.set_title(f"raw records: f_p/2 channel, {np.abs(f[1] - f[0]):.2f} kHz bins", fontsize=13)
    a = axs[1]
    im = a.pcolormesh(f[o], np.arange(p.shape[0]), _db(p / med)[:, o], shading="nearest",
                      cmap="RdBu_r", vmin=-vlim_db, vmax=vlim_db, rasterized=True)
    a.set_xlabel(f"RF - {lo:.4f} MHz (kHz)")
    a.set_ylabel("record #")
    _label_records(a, rs)
    fig.colorbar(im, ax=list(axs), pad=0.06, fraction=0.03, label="dB re median (waterfall)")
    return fig


def plot_raw_track(rs, lines_mhz=(), figsize=(16, 11)):
    """The drive-tracking demodulation: power exactly at f_p(t)/2 (``track_us`` bins) in units
    of its noise expectation, x (exponential, mean 1, for noise). (top) x of every record vs
    time in the record (image), with the instantaneous f_p/2 on the right axis; (bottom left)
    the mean x over records vs the instantaneous f_p/2, the down and up halves of the sweep
    separately, with the +/- 3 sigma noise band: a parametric resonance at f_z shows up at the
    same f_p/2 on both halves; (bottom right) the survival function of all x against e^-x.
    ``lines_mhz``: fixed tones (RF) to mark: the track crosses them, which gives a bump that
    is NOT drive-locked."""
    x, t, fh = rs["track_x"], rs["track_t"], rs["track_fh"]
    n = x.shape[0]
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], width_ratios=[2, 1])
    a = fig.add_subplot(gs[0, :])
    im = a.pcolormesh(t, np.arange(n), x, shading="nearest", cmap="magma", vmin=0, vmax=8, rasterized=True)
    fig.colorbar(im, ax=a, pad=0.06, label="x = power at $f_p/2$ / noise")
    a.set_xlabel("time in record (ms)")
    a.set_ylabel("record #")
    b = a.twinx()
    b.plot(t, np.median(fh, 0), "c--", lw=_LW)
    for L in lines_mhz:
        b.axhline(L, color="w", ls=":", lw=1)
    b.set_ylabel("$f_p/2$ (MHz)", color="c")
    a.set_title(f"drive-tracking demodulation, {rs['track_us']:.0f} us bins (~{1e3 / rs['track_us']:.0f} kHz "
                f"bandwidth following $f_p/2$)", fontsize=13)

    a = fig.add_subplot(gs[1, 0])
    fhm = np.median(fh, 0)
    down = np.gradient(fhm) < 0
    for s, c, lab in ((down, PHASE_COLORS[1], "sweep down"), (~down, PHASE_COLORS[2], "sweep up")):
        oo = np.argsort(fhm[s])
        a.plot(fhm[s][oo], x[:, s].mean(0)[oo], ".-", color=c, lw=_LW, ms=4, label=lab)
    a.axhline(1, color="k", ls="--", lw=_LW_REF, zorder=1, label="noise")
    a.axhspan(1 - 3 / np.sqrt(n), 1 + 3 / np.sqrt(n), color="0.85", zorder=0, label="$\\pm 3\\sigma$")
    for L in lines_mhz:
        a.axvline(L, color="0.4", ls=":", lw=1)
    a.set_xlabel("instantaneous $f_p/2$ (MHz)")
    a.set_ylabel(f"mean x over {n} records")
    a.legend(fontsize=10)

    a = fig.add_subplot(gs[1, 1])
    xs = np.sort(x.ravel())
    sf = 1 - np.arange(xs.size) / xs.size
    a.semilogy(xs, sf, color=_PALETTE[0], lw=_LW_REF, label="all bins")
    a.semilogy(xs, np.exp(-xs), "k--", lw=_LW, label="$e^{-x}$")
    a.set_xlabel("x")
    a.set_ylabel("P(X > x)")
    a.set_ylim(0.5 / xs.size, 1.5)
    a.legend(fontsize=10)
    fig.tight_layout()
    return fig


def plot_raw_spectrogram(rs, j, half_khz=(500.0, 600.0), nperseg=1024, figsize=(16, 6)):
    """One raw record: spectrograms of the drive channel around f_p (left) and the f_p/2
    channel (right), RF axes, with the measured f_p(t) and f_p(t)/2 overlaid (cyan dashed)."""
    from scipy import signal
    z, fs, meta = raw_iq(rs["path"][j])
    fh = rs["f_hold_mhz"] * 1e6
    lo = fh / 2
    sb = -1 if rs["band_rf"][0] > rs["band_rf"][-1] else 1
    dec = int(round(fs / rs["fsd"]))
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    for a, (f0, mult, hk) in zip(axs, ((fh, 2, half_khz[1]), (lo, 1, half_khz[0]))):
        y, fsd = _raw_channel(z, fs, sb * (f0 - lo), dec)
        ff, tt, S = signal.spectrogram(y, fsd, nperseg=nperseg, noverlap=nperseg * 3 // 4,
                                       return_onesided=False)
        o = np.argsort(ff)
        rf = (f0 + sb * ff[o]) / 1e6
        sweep = rs["span_mhz"] * mult / 2                                 # f_p: span, f_p/2: span / 2
        keep = (rf >= f0 / 1e6 - sweep - hk / 1e3) & (rf <= f0 / 1e6 + hk / 1e3)
        a.pcolormesh(tt * 1e3, rf[keep], _db(S[o][keep]), shading="nearest", cmap="magma", rasterized=True)
        a.plot(rs["track_t"], rs["track_fh"][j] * mult, "c--", lw=1)
        a.set_xlabel("time in record (ms)")
        a.set_ylabel("RF (MHz)")
        a.set_title(("drive, $f_p$" if mult == 2 else "$f_p/2$ channel") +
                    f" ({nperseg / fsd * 1e6:.0f} us frames)", fontsize=12)
    fig.suptitle(f"raw record #{j}: t = {rs['t'][j]:.0f} s ({rs['t'][j] / 3600:.3f} h), trigger snr "
                 f"{rs['snr'][j]:.1f}", fontsize=13)
    fig.tight_layout()
    return fig


def jump_onsets(run, jumps, win_s=1.0, search_s=(-4.0, 7.0)):
    """Refine every :func:`find_jumps` jump to the 10 ms block where it happens: the split
    that maximises (in the jump's direction) the mean log power (attenuator profile removed)
    in the ``win_s`` after minus the ``win_s`` before, searched over ``search_s`` around the
    1 s jump time. Returns a dict of arrays: t, step_db, v_ctrl, atten_db, rf_dbm
    (P_detect - ZX73 attenuation: the trap RF at the attenuator output, nominal), dts (time
    since the attenuator trigger), phase (0 hold, 1 down, 2 up), up (bool)."""
    t1 = run["tier1"]
    t = rel_t(run, t1["t"])
    good = (t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0
    lr = np.log(t1["p_mean"].astype(float) / _block_profile(run))
    k, dts = _cycle_index(run)
    W = int(round(win_s / (run["cfg"]["t_blk_ms"] * 1e-3)))
    rows = []
    for q in jumps:
        sl = np.flatnonzero(good & (t >= q["t"] + search_s[0]) & (t <= q["t"] + search_s[1]))
        if sl.size < 3 * W:
            continue
        c = np.cumsum(np.r_[0.0, lr[sl]])
        j = np.arange(W, sl.size - W)
        d = ((c[j + W] - c[j]) - (c[j] - c[j - W])) / W * np.sign(q["step_db"])
        b = sl[j[int(np.argmax(d))]]
        rows.append((q["t"], q["step_db"], t[b], t1["v_ctrl"][b], dts[b], t1["phase"][b]))
    r = np.array(rows, float).reshape(-1, 6)
    p_det = _p_detect(run)
    out = {"t_1s": r[:, 0], "step_db": r[:, 1], "t": r[:, 2], "v_ctrl": r[:, 3], "dts": r[:, 4],
           "phase": r[:, 5].astype(int), "up": r[:, 1] > 0}
    out["atten_db"] = atten_db(run, out["v_ctrl"])
    out["rf_dbm"] = p_det - out["atten_db"] if p_det is not None else np.full(r.shape[0], np.nan)
    return out


def _p_detect(run):
    """Valon trap-RF power (dBm) from the ARTIQ run's arguments (None if not found)."""
    if "p_detect" in run:
        return run["p_detect"]
    run["p_detect"] = None
    try:
        import h5py
        from edes.experiments.analysis import sa_rfsoc_corr as C
        with h5py.File(C._find_h5(run["rid"]), "r") as f:
            run["p_detect"] = float(json.loads(f["expid"][()])["arguments"]["P_detect"])
    except Exception:
        pass
    return run["p_detect"]


def onset_vs_vctrl(run, onsets, edges=None, edge_guard_s=0.5):
    """Rate of up / down onsets per hour spent at each V_ctrl bin (exposure from the good
    tier-1 blocks), Poisson errors, and for each bin the p-value of the up count against a
    flat rate. Onsets within ``edge_guard_s`` of an attenuator trigger edge (start or end of a
    cycle, where the power jumps by ~1 dB in < 0.1 s and dividing out the profile is least
    reliable) are counted separately and left out."""
    from scipy import stats
    t1, cfg = run["tier1"], run["cfg"]
    if edges is None:
        v0, v1 = min(cfg["atten_wave_V"]), max(cfg["atten_wave_V"])
        edges = np.r_[np.linspace(v0 - 1e-3, v1 - 0.05, 8), v1 + 1e-3]   # ramp in 7 bins + the hold
    good = (t1["flags"] & (FLAG_SETTLING | FLAG_AFTER_GAP)) == 0
    k, dts = _cycle_index(run)
    period = cfg["atten_hold_s"] + cfg["atten_wave_t_s"][-1]
    blk_edge = (dts < edge_guard_s) | (dts > period - edge_guard_s) | (k < 0)
    exp_h = np.histogram(t1["v_ctrl"][good & ~blk_edge], edges)[0] * cfg["t_blk_ms"] * 1e-3 / 3600
    at_edge = (onsets["dts"] < edge_guard_s) | (onsets["dts"] > period - edge_guard_s)
    out = {"edges": edges, "exposure_h": exp_h, "n_edge_up": int(np.sum(at_edge & onsets["up"])),
           "n_edge_down": int(np.sum(at_edge & ~onsets["up"]))}
    for name, sel in (("up", onsets["up"]), ("down", ~onsets["up"])):
        n = np.histogram(onsets["v_ctrl"][sel & ~at_edge], edges)[0]
        out["n_" + name] = n
        out["rate_" + name] = n / np.maximum(exp_h, 1e-9)
        lam = n.sum() * exp_h / exp_h.sum()
        out["p_" + name] = stats.poisson.sf(n - 1, lam)
        out["expected_" + name] = lam
    return out


def plot_onsets(run, onsets, stats_=None, highlight=None, figsize=(17, 6)):
    """Where in the attenuator cycle the jumps start: (left) onsets per hour spent at each
    V_ctrl bin, up (green) and down (red), Poisson 1 sigma errors, flat rate dashed; top
    axis: trap RF at the attenuator output (P_detect - ZX73 attenuation); (right) every onset's
    size vs time since the attenuator trigger, over the V_ctrl waveform. ``highlight``: times
    (s) of onsets to ring (the candidates)."""
    st = stats_ or onset_vs_vctrl(run, onsets)
    e = st["edges"]
    nb_ = e.size - 1
    xi = np.arange(nb_)                     # categorical: the hold is a single V_ctrl value
    p_det = _p_detect(run)
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.1, 1]})
    for name, c, off in (("up", "tab:green", -0.2), ("down", "tab:red", 0.2)):
        r, n = st["rate_" + name], st["n_" + name]
        err = np.sqrt(np.maximum(n, 1)) / np.maximum(st["exposure_h"], 1e-9)
        a.bar(xi + off, r, width=0.38, color=c, alpha=0.75, label=f"{name} ({n.sum()})")
        a.errorbar(xi + off, r, yerr=err, fmt="none", ecolor="k", capsize=3, lw=1)
        a.axhline(n.sum() / st["exposure_h"].sum(), color=c, ls="--", lw=1.5)
    labs = []
    for j in range(nb_):
        v0, v1 = e[j], e[j + 1]
        hold = (v1 - v0) < 0.2
        vtxt = f"{v1 - 1e-3:.2f} V hold" if hold else f"{v0:.2f}-{v1:.2f} V"
        rf = (f"\n{p_det - float(atten_db(run, v1 - 1e-3)):.1f} dBm" if hold else
              f"\n{p_det - float(atten_db(run, v0)):.1f}-{p_det - float(atten_db(run, v1)):.1f} dBm") \
            if p_det is not None else ""
        labs.append(f"{vtxt}{rf}\n{st['n_up'][j]} up / {st['exposure_h'][j]:.1f} h")
    a.set_xticks(xi)
    a.set_xticklabels(labs, fontsize=8)
    a.set_xlabel("$V_{ctrl}$ at the onset; trap RF at the attenuator output"
                 + (f" (Valon {p_det:g} dBm - ZX73)" if p_det is not None else ""), fontsize=11)
    a.set_ylabel("onsets per hour at that $V_{ctrl}$")
    a.set_title(f"dashed: flat rate; {st['n_edge_up']} up / {st['n_edge_down']} down within "
                f"0.5 s of a trigger edge left out", fontsize=11)
    a.legend(fontsize=10, loc="upper left")
    cfg = run["cfg"]
    tw = np.asarray(cfg["atten_wave_t_s"], float)
    vw = np.asarray(cfg["atten_wave_V"], float)
    period = cfg["atten_hold_s"] + tw[-1]
    tt = np.r_[tw, tw[-1] + 1e-3, period]
    vv = np.r_[vw, vw[0], vw[0]]
    bb = b.twinx()
    bb.plot(tt, vv, color="0.5", lw=1.2)
    bb.set_ylabel("$V_{ctrl}$ (V)", color="0.5")
    up = onsets["up"]
    b.plot(onsets["dts"][up], onsets["step_db"][up], "^", color="tab:green", ms=6, label="up")
    b.plot(onsets["dts"][~up], onsets["step_db"][~up], "v", color="tab:red", ms=6, label="down")
    for th in highlight or []:
        j = int(np.argmin(np.abs(onsets["t_1s"] - th)))
        b.plot(onsets["dts"][j], onsets["step_db"][j], "o", mfc="none", mec="k", ms=14, mew=1.5)
        b.annotate(f"{th:.0f} s", (onsets["dts"][j], onsets["step_db"][j]), xytext=(8, 6),
                   textcoords="offset points", fontsize=10)
    b.axhline(0, color="k", lw=0.8)
    b.set_xlabel("time since the attenuator trigger at the onset (s)")
    b.set_ylabel("jump (dB)")
    b.set_xlim(-0.5, period + 0.5)
    b.legend(fontsize=10, loc="lower right")
    fig.suptitle(f"RID {run['rid']}: where the power jumps start ({up.sum()} up, {(~up).sum()} down)", fontsize=14)
    fig.tight_layout()
    return fig
