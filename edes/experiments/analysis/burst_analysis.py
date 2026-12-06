#!/usr/bin/env python3
"""
burst_analysis.py
=================
Bursting electron signals (e.g. RID 11613): the cloud dumps its energy into
the readout circuit in a burst, drifts off resonance, cools, and comes back —
so the in-band power is a train of distinct bursts, each a fast rise and a
decay, rather than one smooth decay.

Pipeline (:func:`analyze_bursts`):

1. **In-band power** of the capture, band-filtered and averaged in ``dt_us``
   bins, and its background level (from the quiet end of the capture, or a
   given value).
2. **On-segments**: a Schmitt trigger on the smoothed power (on above
   ``on_x`` × background, off below ``off_x`` × background), short gaps
   merged, short blips dropped.
3. **Distinct decays**: inside each on-segment every peak that stands
   ``prominence`` × above the dip before it starts a decay, which runs to the
   lowest point before the next peak (or to the segment end). Each decay is
   fitted from its peak with a single exponential AND with a double one, both
   decaying into the background level, on a binning adapted to the decay's
   own length (``bins_per_decay`` points; the smoothing used to find the
   peaks scales with the segment too, up to ``smooth_us``), in log10 of the
   power — the in-burst power flickers by factors of several from µs to µs,
   far above the radiometer noise, and in log a single spike cannot drag the
   fit. The double is kept only if it lowers the AIC by more than
   ``aic_margin`` with two distinct time constants. On-segments separated by
   dropouts shorter than ``bridge_us`` are one stretch here, and only their
   on-samples are fitted, so a decay that vanishes for a while in the middle
   (and comes back on the same trend) is one exponential. A peak starts a new decay
   if it stands ``prominence`` × above the dip before it; a "decay" whose
   time constant is undetermined (error > 50 %) or longer than twice its own
   stretch is rejected — switching / flat stretches, not decays.
4. **Spectral windows sized by signal strength**: consecutive on-segments are
   pooled until the pooled spectrum is expected to stand ``snr_target`` above
   its own noise (excess-over-background × sqrt(number of FFT segments)), or
   until ``T_max`` of on-time — a strong burst closes a window quickly, a weak
   stretch keeps collecting. Each window's pooled spectrum is fitted with the
   circuit model (Te held at ``Te_fixed``) for fz and Qe.

One figure, 2×2: spectra with fits | fz and Qe per spectral window;
in-band power [nW] with every decay fit | decay time constants per burst.
"""
from __future__ import annotations

import numpy as np

import edes.experiments.analysis.rfsoc_spectrum as S
import edes.experiments.analysis.sa_rfsoc_corr as C


def _rebin(t, p, k):
    k = max(1, int(k))
    m = (len(p) // k) * k
    if m == 0:
        return t[:0], p[:0]
    return t[:m].reshape(-1, k).mean(1), p[:m].reshape(-1, k).mean(1)


def _on_bins(t, p, on, k, min_cover=0.5):
    """mean time and power of the on-samples in bins of ``k`` samples; bins
    less than ``min_cover`` on (signal dropouts) are left out."""
    k = max(1, int(k))
    m = (len(p) // k) * k
    if m == 0:
        return t[:0], p[:0]
    w = on[:m].reshape(-1, k).astype(float)
    nw = w.sum(1)
    keep = nw >= min_cover * k
    tb = (t[:m].reshape(-1, k) * w).sum(1)[keep] / nw[keep]
    pb = (p[:m].reshape(-1, k) * w).sum(1)[keep] / nw[keep]
    return tb, pb


def _fit_decay(t, p, bg, aic_margin=6.0):
    """single and double exponential into ``bg`` from t[0], fitted to
    log10(power) of the binned trace.

    In log the in-burst flicker (multiplicative, factors of several from bin
    to bin — far above the radiometer noise) weighs the same everywhere and a
    single spike cannot drag the fit, which in linear units it would.
    The double is kept if it lowers AIC = n ln(SSR/n) + 2k by more than
    ``aic_margin`` with two distinct time constants (tau2 > 2 tau1) and both
    components > 5 % of the amplitude. Returns a dict or None."""
    from scipy.optimize import curve_fit
    x = t - t[0]
    y = np.log10(np.maximum(p, bg * 1e-2))
    span = max(x[-1], 1e-12)
    dx = np.median(np.diff(x)) if len(x) > 1 else span
    amp = max(p.max() - bg, bg)
    f1 = lambda x, lA, tau: np.log10(10 ** lA * np.exp(-x / tau) + bg)
    f2 = lambda x, lA1, t1, lA2, t2: np.log10(
        10 ** lA1 * np.exp(-x / t1) + 10 ** lA2 * np.exp(-x / t2) + bg)
    lo_tau, hi_tau = dx / 5, 50 * span
    lA0 = np.log10(amp)
    res = {}
    try:
        po, pc = curve_fit(f1, x, y, p0=[lA0, span / 3],
                           bounds=([lA0 - 4, lo_tau], [lA0 + 2, hi_tau]),
                           maxfev=20000)
        ssr = float(np.sum((y - f1(x, *po)) ** 2))
        res["single"] = (po, pc, ssr, 2)
    except (RuntimeError, ValueError):
        pass
    if len(x) >= 10:
        try:
            po, pc = curve_fit(f2, x, y, p0=[lA0 - 0.2, span / 10, lA0 - 0.5,
                                             span / 2],
                               bounds=([lA0 - 4, lo_tau, lA0 - 4, lo_tau],
                                       [lA0 + 2, hi_tau, lA0 + 2, hi_tau]),
                               maxfev=40000)
            if po[1] > po[3]:
                o = [2, 3, 0, 1]
                po, pc = po[o], pc[np.ix_(o, o)]
            ssr = float(np.sum((y - f2(x, *po)) ** 2))
            res["double"] = (po, pc, ssr, 4)
        except (RuntimeError, ValueError):
            pass
    if not res:
        return None
    n = len(x)
    aic = {k: n * np.log(max(v[2], 1e-12) / n) + 2 * v[3]
           for k, v in res.items()}
    kind = "single" if "single" in res else "double"
    if "double" in res and "single" in res:
        po = res["double"][0]
        A1, A2 = 10 ** po[0], 10 ** po[2]
        if (aic["double"] < aic["single"] - aic_margin and po[3] > 2 * po[1]
                and min(A1, A2) > 0.05 * (A1 + A2)):
            kind = "double"
    po, pc, ssr, k = res[kind]
    pe = np.sqrt(np.abs(np.diag(pc)))
    f = f1 if kind == "single" else f2
    out = {"kind": kind, "t0": t[0], "t1": t[-1], "popt": po, "perr": pe,
           "rms_log": np.sqrt(ssr / n), "n_bins": n, "dt": dx,
           "curve_t": np.linspace(t[0], t[-1], 200), "aic": aic,
           "models": {k: (v[0], np.sqrt(np.abs(np.diag(v[1]))), v[2])
                      for k, v in res.items()}}
    out["curve_p"] = 10 ** f(out["curve_t"] - t[0], *po)
    if kind == "single":
        out.update(tau=po[1], tau_err=pe[1], A=10 ** po[0])
    else:
        out.update(tau=po[1], tau_err=pe[1], tau_slow=po[3],
                   tau_slow_err=pe[3], A=10 ** po[0] + 10 ** po[2],
                   A_fast=10 ** po[0], A_slow=10 ** po[2])
    return out


def _fit_background(noise, lo_mhz, rbw_khz, sideband, center, span,
                    tank_guard_mhz, n_restarts, model_kw, bspec=None):
    """background spectrum of RID ``noise`` in ``center`` ± ``span``/2 and
    its circuit-model fit; returns (f, dBm, spur mask, fit, rbw). ``bspec``:
    the background spectrum (:func:`rfsoc_spectrum.background_spectrum`),
    if already at hand."""
    import edes.modules.detection.detection_utils as U
    if bspec is None:
        bspec = S.background_spectrum(noise, lo_mhz=lo_mhz, rbw_khz=rbw_khz,
                                      sideband=sideband)
    f_b, p_b = S._crop(bspec["f"], bspec["p"], center, span)
    d_b = S.counts2_to_dbm(p_b)
    spur = S.find_spurs(f_b, d_b, width_hz=1e6)
    # the tank itself is only ~f0/Qr ~ 1 MHz wide, i.e. 2-3 bins at a few
    # hundred kHz RBW, and find_spurs takes its peak for a spur: masked, the
    # background fit (and every burst fit, which drops the same bins) never
    # sees the line centre and comes out ~2.5 dB low there
    f_tank = f_b[np.argmax(d_b)]
    spur &= np.abs(f_b - f_tank) > tank_guard_mhz * 1e6
    p0 = list(U.NOISE_FIT_P0)
    p0[6] = f_tank / 1e6
    nlo, nhi = list(U.NOISE_FIT_LO), list(U.NOISE_FIT_HI)
    nlo[6], nhi[6] = (center - span / 2) / 1e6, (center + span / 2) / 1e6
    nf = U.fit_noise_spectrum(f_b[~spur], d_b[~spur], bspec["rbw"], p0=p0,
                              lo=nlo, hi=nhi, n_restarts=n_restarts,
                              **model_kw)
    return f_b, d_b, spur, nf, bspec["rbw"]


def _fit_window(run, m, wins_ms, lo, sideband, rbw_khz, center, span,
                f_spurs, npar, Te_fixed, n_restarts, model_kw):
    """spectrum of the time windows ``wins_ms`` [(t0, t1) ms] and its
    circuit-model fit (Te held at ``Te_fixed``); bins at the background's
    spurs ``f_spurs`` are left out of the fit. Raises if the fit fails."""
    import edes.modules.detection.detection_utils as U
    zs, fsz, _ = S.load_iq_windows(run, m, tlim=wins_ms, time_unit="ms")
    sx = S.spectrum(zs, fsz, lo=lo, rbw_hz=rbw_khz * 1e3,
                    sideband=sideband, quiet=True)
    del zs
    f, pw = S._crop(sx["f"], sx["p"], center, span)
    pd = S.counts2_to_dbm(pw)
    use = np.ones(len(f), bool)
    df = np.median(np.diff(f))
    for fc in f_spurs:
        use &= np.abs(f - fc) > 0.6 * df
    w = {"f": f, "p_dbm": pd, "rbw": sx["rbw"], "nseg": sx["nseg"],
         "fit_mask": use, "segments": list(wins_ms)}
    r = U.fit_signal_spectrum(
        f[use], pd[use], npar, sx["rbw"], p0=[1e5, Te_fixed, center / 1e6, 10],
        lo=[1, 1, (center - span / 2) / 1e6, 1],
        hi=[1e10, 1e7, (center + span / 2) / 1e6, 1000],
        fixed={"Te": Te_fixed}, n_restarts=n_restarts, **model_kw)
    w.update(fz_MHz=r["popt"][2], fz_err=r["perr"][2], Qe=r["popt"][3],
             Qe_err=r["perr"][3], n=r["popt"][0], n_err=r["perr"][0],
             rms=r["rms"], popt=r["popt"], at_bound=r["at_bound"])
    return w


def analyze_bursts(rid, noise=None, event=1, tlim=(0, 15), band_mhz=None,
                   center_mhz=None, span_mhz=20.0, lo_mhz=None, sideband=-1,
                   dt_us=1.0, skip_us=10.0, plot_bin_us=5.0, smooth_us=20.0, bg_w=None, on_x=3.0, off_x=1.5,
                   merge_us=3.0, min_on_us=10.0, bridge_us=200.0, prominence=5.0,
                   min_decay_us=8.0, min_tau_us=100.0, bins_per_decay=25, aic_margin=6.0,
                   rbw_khz=200.0, snr_target=300.0, T_min_us=100.0,
                   T_max_us=1000.0, Te_fixed=3000.0, n_restarts=60,
                   tank_guard_mhz=2.0, split_spikes=False, spike_x=20.0,
                   spike_prominence=5.0, spike_sep_us=2.0,
                   model_kw=None, plot=True, n_show=3, big_font=True, lw=1.2,
                   quiet=False):
    """Burst-by-burst analysis of one capture (module docstring).

    Times: ``tlim`` in ms; ``dt_us`` (power-trace bin), ``smooth_us``
    (smoothing for the on/off trigger), ``merge_us``, ``min_on_us``,
    ``min_decay_us``, ``T_min_us`` / ``T_max_us`` (on-time per spectral
    window) in µs. ``min_tau_us``: only decays at least this slow are kept
    (the slow time constant for a double exponential); peaks are then also
    looked for on that scale, so µs flicker inside a burst does not split it
    into fast fragments. 0 keeps every decay. ``bridge_us``: on-segments
    separated by dropouts shorter than this are treated as one stretch for
    the decay fits, which use only the on-samples (0 = every on-segment on
    its own). ``bg_w``: background in-band power [W]; default the median
    of the capture after the last on-segment (so ``tlim`` should reach into
    the quiet part). ``noise``: background RID for the spectral model.
    ``tank_guard_mhz``: nothing within this of the background's peak (the
    tank) is masked as a spur. ``split_spikes``: before the spectral windows
    are formed, every on-segment holding several spikes (peaks of the
    ``dt_us`` trace above ``spike_x`` x background, standing
    ``spike_prominence`` x above the dip between them, at least
    ``spike_sep_us`` apart) is cut at the lowest point between neighbouring
    spikes, so with a ``T_max_us`` below one spike every window holds ONE
    spike.

    Returns ``{"t", "p_w", "bg_w", "segments" [(t0, t1) s], "decays" [dicts:
    kind, t0, t1, tau, tau_err, (tau_slow, tau_slow_err), A, ...],
    "windows" [dicts: t0, t1, t_on, snr_est, fz_MHz, fz_err, Qe, Qe_err, n,
    rms, f, p_dbm], "noise", "fig"}`` (times in s, powers in W)."""
    import edes.modules.detection.detection_utils as U
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks
    model_kw = dict(model_kw or {})
    run = S._as_run(rid)
    ms = S._events(run, [event])
    if not ms:
        raise ValueError(f"RID {rid} has no capture {event}")
    m = ms[0]
    lo = S.lo_hz(run, lo_mhz)
    center = float(center_mhz) * 1e6 if center_mhz is not None else lo
    span = float(span_mhz) * 1e6
    band = (tuple(float(x) * 1e6 for x in band_mhz) if band_mhz is not None
            else (center - span / 2, center + span / 2))
    B = band[1] - band[0]

    # 1. in-band power
    n_pts = int(round((tlim[1] - tlim[0]) * 1e3 / dt_us))
    tr = S.band_power_trace(run, m, band, lo=lo, sideband=sideband, tlim=tlim,
                            time_unit="ms", n_points=n_pts)
    t, p = tr["t"], tr["p_w"]
    dt = float(np.median(np.diff(t)))

    # 2. on-segments
    ks = max(1, int(round(smooth_us * 1e-6 / dt)))
    ps = uniform_filter1d(p, ks, mode="nearest")
    bg0 = float(np.median(p)) if bg_w is None else float(bg_w)
    for _ in range(2):                 # background from the quiet part
        on = S._schmitt(ps, off_x * bg0, on_x * bg0)
        if bg_w is None:
            last = np.flatnonzero(on)
            quiet_part = p[last[-1] + 1:] if len(last) else p
            if len(quiet_part) > 50:
                bg0 = float(np.median(quiet_part))
    bg = bg0
    on = S._schmitt(ps, off_x * bg, on_x * bg)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    segs = [[a, b] for a, b in zip(edges[::2], edges[1::2])]
    merged = []
    for a, b in segs:                  # merge short gaps
        if merged and (a - merged[-1][1]) * dt < merge_us * 1e-6:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    # the first ``skip_us`` of the capture carry a start-up transient
    i_skip = int(np.searchsorted(t, t[0] + skip_us * 1e-6))
    segs = [(max(a, i_skip), b) for a, b in merged if b > i_skip]
    segs = [(a, b) for a, b in segs if (b - a) * dt >= min_on_us * 1e-6]
    if not quiet:
        on_t = sum(b - a for a, b in segs) * dt
        print(f"[bursts] RID {rid} ev {event}: background "
              f"{bg*1e9:.3g} nW, {len(segs)} on-segments, "
              f"{on_t*1e3:.3g} ms on in total")

    # 3. distinct decays inside each group of on-segments, on a scale set by
    #    the group: binning follows its length, so a 10 µs dump and a 500 µs
    #    burst are each resolved by ~bins_per_decay points. On-segments split
    #    only by dropouts shorter than ``bridge_us`` form one group, and only
    #    the on-samples enter the envelope and the fit, so a decay whose signal
    #    vanishes for a while in the middle is fitted as one exponential.
    decays, n_rej, n_fast = [], 0, 0
    min_tau = float(min_tau_us or 0) * 1e-6
    min_len = max(min_decay_us * 1e-6, min_tau)   # shortest stretch fitted
    on_m = np.zeros(len(p), bool)
    for a, b in segs:
        on_m[a:b] = True
    groups = []
    for a, b in segs:
        if groups and (a - groups[-1][1]) * dt < bridge_us * 1e-6:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    for a, b in groups:
        nseg = b - a
        ksm = int(np.clip(nseg / 15, 1,
                          max(1, max(smooth_us * 1e-6, min_tau / 5) / dt)))
        ei, ev = _on_bins(np.arange(a, b), p[a:b], on_m[a:b], ksm)
        if len(ev) < 3:
            continue
        ei = ei.astype(int)
        seg = np.log10(np.maximum(ev, bg * 1e-2))
        pk, _ = find_peaks(np.r_[-np.inf, seg, -np.inf],
                           prominence=np.log10(prominence),
                           distance=max(1, int(min_len / (ksm * dt))))
        pk = pk - 1
        if not len(pk):
            pk = np.array([int(np.argmax(seg))])
        for j, i0 in enumerate(pk):
            if j + 1 < len(pk):               # to the dip before the next peak
                i1 = i0 + int(np.argmin(seg[i0:pk[j + 1]]))
            else:
                i1 = len(seg)
            s0 = ei[i0]
            s1 = ei[i1] if i1 < len(ei) else b
            if (s1 - s0) * dt < min_len:
                continue
            k = max(1, int(on_m[s0:s1].sum() / bins_per_decay))
            tt, pp = _on_bins(t[s0:s1], p[s0:s1], on_m[s0:s1], k)
            if len(pp) < 6:
                continue
            d = _fit_decay(tt, pp, bg, aic_margin)
            # a "decay" whose time constant is undetermined or longer than
            # the stretch it was fitted on is a flat / switching stretch
            span_d = tt[-1] - tt[0]
            if d is not None:
                tau_last = d.get("tau_slow", d["tau"])
                bad = (tau_last > 2 * span_d or not d["tau_err"] < 0.5 * d["tau"]
                       or d["tau"] < dt          # faster than one bin
                       or (d["kind"] == "double"
                           and not d["tau_slow_err"] < d["tau_slow"]))
                if bad:
                    d, n_rej = None, n_rej + 1
                elif tau_last < min_tau:      # a fast dump, not kept
                    d, n_fast = None, n_fast + 1
            if d is not None:
                d["peak_w"] = float(ev[i0])
                d["segment"] = (t[a], t[b - 1])
                d["on_frac"] = float(on_m[s0:s1].mean())
                d["n_dropouts"] = int(np.sum(np.diff(on_m[s0:s1].astype(int))
                                             == -1))
                d["fit_t"], d["fit_p"] = tt, pp
                decays.append(d)
    if not quiet:
        nd = sum(d["kind"] == "double" for d in decays)
        if decays:
            tau = np.array([d["tau"] for d in decays]) * 1e6
            print(f"[bursts] decay time (fast, if double): median "
                  f"{np.median(tau):.3g} µs, 10–90 % {np.percentile(tau, 10):.3g}"
                  f"–{np.percentile(tau, 90):.3g} µs")
        print(f"[bursts] {len(decays)} decays fitted: {len(decays) - nd} "
              f"single, {nd} double exponential ({n_rej} rejected as "
              f"undetermined / not decaying, {n_fast} faster than "
              f"{min_tau_us:g} µs dropped); "
              f"{sum(d['n_dropouts'] > 0 for d in decays)} span signal dropouts")

    # 4. spectral windows sized by signal strength
    spec_segs = segs
    if split_spikes:
        spec_segs = []
        for a, b in segs:
            lp = np.log10(np.maximum(p[a:b], bg * 1e-2))
            pk, _ = find_peaks(np.r_[-np.inf, lp, -np.inf],
                               height=np.log10(spike_x * bg),
                               prominence=np.log10(spike_prominence),
                               distance=max(1, int(spike_sep_us * 1e-6 / dt)))
            pk = pk - 1
            cuts = [a] + [a + i + int(np.argmin(lp[i:j]))
                          for i, j in zip(pk[:-1], pk[1:])] + [b]
            spec_segs += [(x, y) for x, y in zip(cuts[:-1], cuts[1:]) if y > x]
        if not quiet:
            print(f"[bursts] split_spikes: {len(segs)} on-segments -> "
                  f"{len(spec_segs)} pieces of one spike each")
    enbw = S._ENBW.get("hann", 1.5)
    fs = S._capture_fs(run, m)
    nseg_len = enbw * fs / (rbw_khz * 1e3) / fs          # s per FFT segment
    groups, cur = [], []
    for a, b in spec_segs:
        if (b - a) * dt < nseg_len:
            continue
        cur.append((a, b))
        t_on = sum(y - x for x, y in cur) * dt
        idx = np.concatenate([np.arange(x, y) for x, y in cur])
        xs = max(float(np.mean(p[idx])) / bg - 1.0, 0.0)
        nseg = sum(max(1, int(((y - x) * dt) / (nseg_len / 2)) - 1)
                   for x, y in cur)
        snr = xs * np.sqrt(nseg)
        if (t_on >= T_min_us * 1e-6 and snr >= snr_target) or \
                t_on >= T_max_us * 1e-6:
            groups.append((list(cur), t_on, snr))
            cur = []
    if cur:
        t_on = sum(y - x for x, y in cur) * dt
        if t_on >= T_min_us * 1e-6 / 2:
            idx = np.concatenate([np.arange(x, y) for x, y in cur])
            xs = max(float(np.mean(p[idx])) / bg - 1.0, 0.0)
            groups.append((list(cur), t_on, np.nan))
    # background spectrum and its model at the same RBW
    if noise is None:
        raise ValueError("give the background RID as noise=<rid>")
    f_b, d_b, spur, nf, b_rbw = _fit_background(
        noise, lo_mhz, rbw_khz, sideband, center, span, tank_guard_mhz,
        n_restarts, model_kw)
    npar = nf["popt"]
    if not quiet:
        print(f"[bursts] background fit rms {nf['rms']:.2f} dB, tank at "
              f"{nf['params']['f0_MHz']:.3f} MHz; {len(groups)} spectral "
              f"windows")
    windows = []
    for g, t_on, snr in groups:
        wins = [((t[x] - dt / 2) * 1e3, (t[y - 1] + dt / 2) * 1e3)
                for x, y in g]
        try:
            w = _fit_window(run, m, wins, lo, sideband, rbw_khz, center, span,
                            f_b[spur], npar, Te_fixed, n_restarts, model_kw)
        except (RuntimeError, ValueError) as e:
            if not quiet:
                print(f"[bursts] window {len(windows)}: fit failed ({e})")
            continue
        w.update(t0=t[g[0][0]], t1=t[g[-1][1] - 1], t_on=t_on, snr_est=snr)
        windows.append(w)
        if not quiet:
            print(f"  window {(w['t0'])*1e3:7.3f}–{w['t1']*1e3:7.3f} ms, "
                  f"{t_on*1e6:6.0f} µs on: fz {w['fz_MHz']:.2f} MHz, "
                  f"Qe {w['Qe']:.1f}, rms {w['rms']:.2f} dB", flush=True)
    out = {"rid": rid, "event": event, "t": t, "p_w": p, "bg_w": bg,
           "band_hz": band, "lo_hz": lo, "sideband": sideband,
           "segments": [(t[a], t[b - 1]) for a, b in segs], "decays": decays,
           "windows": windows, "noise": nf, "noise_params": npar,
           "model_kw": model_kw, "background": {"f": f_b, "p_dbm": d_b,
                                                    "rbw": b_rbw},
           "Te_fixed": Te_fixed, "plot_bin_us": plot_bin_us,
           "min_tau_us": min_tau_us, "n_fast": n_fast, "fig": None}
    if plot:
        out["fig"] = plot_bursts(out, n_show=n_show, big_font=big_font, lw=lw)
    return out


def plot_bursts(res, n_show=3, big_font=True, lw=1.2):
    """the 2×2 burst figure"""
    import matplotlib.pyplot as plt
    import edes.modules.detection.detection_utils as U
    W, D = res["windows"], res["decays"]
    with C._rc(big_font=big_font):
        fig, ax = plt.subplots(2, 2, constrained_layout=True, figsize=(15, 9))

        # spectra: the strongest, a middling and the weakest window
        a = ax[0, 0]
        bgd = res["background"]
        a.plot(bgd["f"] / 1e6, bgd["p_dbm"], color="k", ls=(0, (5, 2.5)),
               lw=lw * 1.6, zorder=1.8, label="background")
        if W:
            peak = np.array([np.max(w["p_dbm"]) for w in W])
            order = np.argsort(peak)[::-1]
            pick = order[np.unique(np.linspace(0, len(W) - 1, min(n_show, len(W)))
                                   .astype(int))]
            for k, i in enumerate(pick):
                w, col = W[i], f"C{k}"
                a.plot(w["f"] / 1e6, w["p_dbm"], color=col, lw=lw * 0.7,
                       alpha=0.5)
                a.plot(w["f"] / 1e6,
                       U.hot_electron_signal_dbm(w["f"], *w["popt"],
                                                 *res["noise_params"],
                                                 rbw=w["rbw"],
                                                 **res["model_kw"]),
                       color=col, lw=lw * 1.8,
                       label=f"{w['t0']*1e3:.3g}–{w['t1']*1e3:.3g} ms")
        a.set(xlabel="Frequency (MHz)", ylabel="Power spectrum (dBm)",
              title=f"RID {res['rid']} ev {res['event']} — spectral windows "
                    f"sized by signal strength")
        a.legend(fontsize="small")

        # fz and Qe per spectral window, x error = the window's extent
        a = ax[0, 1]
        if W:
            tm = np.array([(w["t0"] + w["t1"]) / 2 for w in W]) * 1e3
            xe = np.array([(w["t1"] - w["t0"]) / 2 for w in W]) * 1e3
            Qe = np.array([w["Qe"] for w in W])
            Qerr = np.array([w["Qe_err"] for w in W])
            fz = np.array([w["fz_MHz"] for w in W])
            ferr = np.array([w["fz_err"] for w in W])
            a.errorbar(tm, Qe, Qerr, xe, fmt="o", ms=5, color="C0", lw=lw,
                       capsize=2, label="$Q_e$")
            a2 = a.twinx()
            a2.errorbar(tm, fz, ferr, xe, fmt="s", ms=5, color="tab:red",
                        lw=lw, capsize=2, label="$f_z$")
            a2.set_ylabel("Resonance frequency $f_z$ (MHz)")
            a2.grid(False)
            h1, l1 = a.get_legend_handles_labels()
            h2, l2 = a2.get_legend_handles_labels()
            a.legend(h1 + h2, l1 + l2, fontsize="small")
        a.set(xlabel="Time (ms)", ylabel="Electron quality factor $Q_e$",
              title=f"per spectral window ($T_e$ held at "
                    f"{res['Te_fixed']:g} K)")

        # in-band power with every decay fit
        a = ax[1, 0]
        kb = max(1, int(round(res.get("plot_bin_us", 5.0) * 1e-6
                              / np.median(np.diff(res["t"])))))
        tb, pb = _rebin(res["t"], res["p_w"], kb)
        a.plot(tb * 1e3, pb * 1e9, color="C0", lw=lw * 0.6, zorder=2,
               label=f"in-band power ({res.get('plot_bin_us', 5.0):g} µs bins)")
        a.axhline(res["bg_w"] * 1e9, color="k", ls="--", lw=lw * 1.5,
                  label="background")
        for k, d in enumerate(D):
            a.plot(d["curve_t"] * 1e3, d["curve_p"] * 1e9, color="tab:red",
                   lw=lw * 1.5, zorder=3,
                   label="exp. decay fits" if k == 0 else None)
        a.set(yscale="log", xlabel="Time (ms)", ylabel="In-band power (nW)",
              title=f"{len(D)} decays"
                    + (f" with $\\tau \\geq$ {res['min_tau_us']:g} µs"
                       if res.get("min_tau_us") else "") + ": "
                    f"{sum(d['kind'] == 'single' for d in D)} single, "
                    f"{sum(d['kind'] == 'double' for d in D)} double exp.")
        a.legend(fontsize="small", loc="upper right")

        # decay parameters vs burst time
        a = ax[1, 1]
        if D:
            tp = np.array([d["t0"] for d in D]) * 1e3
            sg = np.array([d["kind"] == "single" for d in D])
            tau = np.array([d["tau"] for d in D]) * 1e6
            terr = np.array([d["tau_err"] for d in D]) * 1e6
            a.errorbar(tp[sg], tau[sg], terr[sg], fmt="o", ms=4, color="C0",
                       lw=lw * 0.8, capsize=1.5, label=r"$\tau$ (single)")
            if (~sg).any():
                ts = np.array([d.get("tau_slow", np.nan) for d in D]) * 1e6
                tse = np.array([d.get("tau_slow_err", np.nan)
                                for d in D]) * 1e6
                a.errorbar(tp[~sg], tau[~sg], terr[~sg], fmt="v", ms=5,
                           color="C1", lw=lw * 0.8, capsize=1.5,
                           label=r"$\tau_1$ (double, fast)")
                a.errorbar(tp[~sg], ts[~sg], tse[~sg], fmt="^", ms=5,
                           color="C2", lw=lw * 0.8, capsize=1.5,
                           label=r"$\tau_2$ (double, slow)")
            a.set_yscale("log")
            a2 = a.twinx()
            a2.plot(tp, np.array([d["A"] for d in D]) * 1e9, "x",
                    color="tab:red", ms=5, label="decay amplitude")
            a2.set(yscale="log", ylabel="Decay amplitude (nW)")
            a2.grid(False)
            h1, l1 = a.get_legend_handles_labels()
            h2, l2 = a2.get_legend_handles_labels()
            a.legend(h1 + h2, l1 + l2, fontsize="small")
        a.set(xlabel="Burst peak time (ms)", ylabel=r"Decay time ($\mu$s)",
              title="decay fit parameters per burst")
        for a in ax.flat:
            a.grid(True, alpha=0.4)
    return fig


def fit_envelope_decay(res, tlim, bin_us=50.0, start_at_max=True,
                       aic_margin=6.0, extend_ms=None, plot=True,
                       big_font=True, lw=1.2, quiet=False):
    """one exponential decay over a long stretch ``tlim`` (ms) of an
    :func:`analyze_bursts` result, ignoring the signal dropouts: only the
    on-samples (inside ``res["segments"]``) are binned (``bin_us`` bins,
    bins mostly in a dropout left out) and fitted, in log10 of the power,
    with a single and a double exponential into the background
    (:func:`_fit_decay`; the double is kept if it lowers the AIC by more
    than ``aic_margin``). ``start_at_max``: the fit starts at the highest
    on-bin in the first fifth of ``tlim``. The figure shows the trace, the
    fitted on-envelope, both fits (continued dashed for ``extend_ms`` past
    the window, default to the end of the signal) and the log residuals.
    Returns the :func:`_fit_decay` dict plus ``fig``, ``env_t``, ``env_p``."""
    import matplotlib.pyplot as plt
    t, p, bg = res["t"], res["p_w"], res["bg_w"]
    dt = float(np.median(np.diff(t)))
    on = np.zeros(len(t), bool)
    for a, b in res["segments"]:
        on[(t >= a) & (t <= b)] = True
    m = np.flatnonzero((t >= tlim[0] * 1e-3) & (t <= tlim[1] * 1e-3))
    k = max(1, int(round(bin_us * 1e-6 / dt)))
    tt, pp = _on_bins(t[m], p[m], on[m], k)
    if start_at_max and len(tt):
        head = tt <= tt[0] + (tt[-1] - tt[0]) / 5
        i0 = int(np.argmax(np.where(head, pp, -np.inf)))
        tt, pp = tt[i0:], pp[i0:]
    if len(tt) < 6:
        raise ValueError("too few on-bins in tlim")
    d = _fit_decay(tt, pp, bg, aic_margin)
    if d is None:
        raise RuntimeError("decay fit failed")
    d.update(env_t=tt, env_p=pp, on_frac=float(on[m].mean()), fig=None)
    if not quiet:
        for kind, (po, pe, ssr) in d["models"].items():
            if kind == "single":
                txt = (f"tau {po[1]*1e6:.4g} ± {pe[1]*1e6:.2g} µs, "
                       f"A {10**po[0]*1e9:.3g} nW")
            else:
                txt = (f"tau1 {po[1]*1e6:.4g} ± {pe[1]*1e6:.2g} µs "
                       f"(A1 {10**po[0]*1e9:.3g} nW), tau2 {po[3]*1e6:.4g} "
                       f"± {pe[3]*1e6:.2g} µs (A2 {10**po[2]*1e9:.3g} nW)")
            print(f"[envelope] {kind:6s}: {txt}; rms "
                  f"{np.sqrt(ssr / len(tt)):.3f} dec, AIC "
                  f"{d['aic'][kind]:.1f}" + ("  <- kept" if kind == d["kind"]
                                            else ""))
    if not plot:
        return d
    f1 = lambda x, lA, tau: 10 ** lA * np.exp(-x / tau) + bg
    f2 = lambda x, lA1, t1, lA2, t2: (10 ** lA1 * np.exp(-x / t1)
                                      + 10 ** lA2 * np.exp(-x / t2) + bg)
    fun = {"single": f1, "double": f2}
    on_seg = [s for s in res["segments"] if s[1] > tt[0]]
    t_end = (tt[-1] + extend_ms * 1e-3 if extend_ms is not None
             else max(tt[-1], on_seg[-1][1] if on_seg else tt[-1]))
    with C._rc(big_font=big_font):
        fig, (a, ar) = plt.subplots(
            2, 1, sharex=True, constrained_layout=True, figsize=(11, 7.5),
            gridspec_kw={"height_ratios": [3, 1]})
        kb = max(1, int(round(5e-6 / dt)))
        sel = (t >= tt[0] - 0.3e-3) & (t <= t_end + 0.3e-3)
        tb, pb = _rebin(t[sel], p[sel], kb)
        a.plot(tb * 1e3, pb * 1e9, color="C0", lw=lw * 0.5, alpha=0.6,
               zorder=2, label="in-band power (5 µs bins)")
        a.axhline(bg * 1e9, color="k", ls="--", lw=lw * 1.5,
                  label="background")
        a.plot(tt * 1e3, pp * 1e9, "o", ms=3.5, color="k", zorder=3,
               label=f"on-state envelope ({bin_us:g} µs bins)")
        xf = np.linspace(tt[0], tt[-1], 400)
        xe = np.linspace(tt[-1], t_end, 200)
        for kind, col in (("single", "C1"), ("double", "tab:red")):
            if kind not in d["models"]:
                continue
            po, pe, ssr = d["models"][kind]
            if kind == "single":
                lab = rf"single: $\tau$ = {po[1]*1e6:.3g} µs"
            else:
                lab = (rf"double: $\tau_1$ = {po[1]*1e6:.3g} µs, "
                       rf"$\tau_2$ = {po[3]*1e6:.3g} µs")
            lab += rf" ($\Delta$AIC {d['aic'][kind] - min(d['aic'].values()):.0f})"
            a.plot(xf * 1e3, fun[kind](xf - tt[0], *po) * 1e9, color=col,
                   lw=lw * 2 if kind == d["kind"] else lw * 1.2, zorder=4,
                   label=lab)
            if t_end > tt[-1]:
                a.plot(xe * 1e3, fun[kind](xe - tt[0], *po) * 1e9, color=col,
                       ls=":", lw=lw * 1.2, zorder=4)
            r = np.log10(pp) - np.log10(fun[kind](tt - tt[0], *po))
            ar.plot(tt * 1e3, r, "o-", ms=3, lw=lw * 0.6, color=col,
                    label=kind)
        a.axvspan(tt[0] * 1e3, tt[-1] * 1e3, color="0.9", zorder=0,
                  label="fit window")
        a.set(yscale="log", ylabel="In-band power (nW)",
              title=f"RID {res.get('rid')} ev {res.get('event')}: on-state "
                    f"decay {tt[0]*1e3:.2f}–{tt[-1]*1e3:.2f} ms "
                    f"(dropouts ignored, {d['on_frac']*100:.0f} % on)")
        a.legend(fontsize="small", loc="upper right")
        ar.axhline(0, color="k", lw=lw)
        ar.set(xlabel="Time (ms)", ylabel="log$_{10}$ residual")
        ar.legend(fontsize="small", ncol=2)
        for x in (a, ar):
            x.grid(True, alpha=0.4)
    d["fig"] = fig
    return d


def _drive_half_at(run, m, sideband, tc):
    """half the measured drive frequency [MHz] at times ``tc`` [s], and
    whether the drive was on then; off -> the previous drive period's value,
    NaN before the first period. Also returns the drive-ON spans [s]."""
    spans = S.drive_windows(run, m, sideband=sideband, thresh=0.25,
                            time_unit="s", quiet=True)
    df = S.drive_frequency(run, m, sideband=sideband, spans=spans,
                           time_unit="s")
    f_sp = np.array([np.nanmedian(df["f_mhz"][(df["t"] >= u) & (df["t"] <= v)])
                     if np.any(np.isfinite(df["f_mhz"][(df["t"] >= u)
                                                       & (df["t"] <= v)]))
                     else np.nan for u, v in spans])
    out, on = np.full(len(tc), np.nan), np.zeros(len(tc), bool)
    for i, t in enumerate(tc):
        prev = [k for k, (u, v) in enumerate(spans) if u <= t]
        if prev:
            k = prev[-1]
            out[i], on[i] = f_sp[k] / 2, t <= spans[k][1]
    return out, on, spans


def _legend_headroom(axs, db=10.0):
    """raise the shared top of the spectrum panels ``db`` above the highest
    data point, so the legends sit above the data instead of on it."""
    top = max(np.nanmax(l.get_ydata()) for a in axs for l in a.get_lines()
              if len(np.atleast_1d(l.get_ydata())) > 2)
    axs[0].set_ylim(top=top + db)


def _draw_spectrum(a, res, w, col, ff, bfit, dstyle, fd, fd_on, lw,
                   bg_legend, label=None):
    """one window's spectrum panel: background (grey) and its fit (black),
    the window's data and fit (``col``; n, fe, Qe in the legend) and
    f_drive/2 (red dashed, if ``fd`` is finite)."""
    import edes.modules.detection.detection_utils as U
    bgd = res["background"]
    hb = a.plot(bgd["f"] / 1e6, bgd["p_dbm"], color="0.6", zorder=1.8,
                label="background", **dstyle)
    hb += a.plot(ff / 1e6, bfit, color="k", lw=lw * 1.4, zorder=1.9,
                 label="background fit")
    h = a.plot(w["f"] / 1e6, w["p_dbm"], color=col, alpha=0.9, zorder=2,
               label=label or f"FFT window from {w['t0']*1e3:.3f} ms",
               **dstyle)
    h += a.plot(ff / 1e6,
                U.hot_electron_signal_dbm(ff, *w["popt"], *res["noise_params"],
                                          rbw=w["rbw"], **res["model_kw"]),
                color=col, lw=lw * 1.4, zorder=3,
                label=(f"fit: $n_e$ = {S._sci_pm(w['n'], w['n_err'])}"
                       f"\n$f_e$ = {w['fz_MHz']:.2f} ± {w['fz_err']:.2f} MHz"
                       f"\n$Q_e$ = {w['Qe']:.1f} ± {w['Qe_err']:.1f}"))
    if np.isfinite(fd):
        h.append(a.axvline(fd, color="tab:red", ls="--", lw=lw, zorder=2.5,
                           label=rf"$f_\mathrm{{drive}}/2$ = {fd:.2f} MHz"
                                 + ("" if fd_on else
                                    " (drive off: previous period)")))
    lkw = dict(fontsize="xx-small", framealpha=0.6, handlelength=1.2,
               labelspacing=0.25, borderpad=0.3, handletextpad=0.4)
    a.legend(handles=h, loc="upper right", **lkw)
    if bg_legend:
        a.add_artist(a.get_legend())
        a.legend(handles=hb, loc="upper left", **lkw)
    a.grid(True, alpha=0.4)


def plot_burst_windows(res, fine_ns=40.0, pad_us=15.0, show_drive=True,
                       marker=".", ms=5, n_curve=2000, spec_width=9.0,
                       overview_h=2.4, big_font=True, lw=1.2):
    """every spectral window of :func:`analyze_bursts` on its own — run it
    with ``T_max_us`` below the shortest burst so each burst is one window.

    Top (``overview_h`` inches tall): the in-band power over the whole
    analysed capture in ``dt_us`` bins, every spectral window marked in its
    row's colour, the drive-ON spans shaded green (``show_drive``).
    Then one row per window (``big_font``: the lab's big_plt_font style; the
    spectra are ``spec_width`` inches wide). Left: the burst's spectrum,
    all rows on a shared frequency axis
    (data as ``marker`` points of size ``ms``, fit solid; ``marker=None``
    joins the data with a thin line instead), each with the background in
    grey and its fit in black, the fitted n, fe, Qe in the legend (Te held at
    ``Te_fixed``, so n is the electron number at that temperature); the fits
    are drawn on an ``n_curve``-point frequency grid. Right: the burst in the
    time domain, ``pad_us`` either side — the in-band power
    re-filtered from the raw record in ``fine_ns`` bins (the band is ~30 MHz
    wide, so ~40 ns is about its own resolution and shows the real
    fluctuation), the window that was Fourier transformed shaded, and an
    inset zoomed onto the spikes (their span marked by a grey bar along the
    bottom).

    ``show_drive``: half the drive frequency, measured from its crosstalk
    (:func:`S.drive_frequency`), as a red dashed line in every spectrum —
    the previous drive period's frequency (said so in the legend) if the
    drive was off during the burst; a burst before the first drive period
    gets none."""
    import matplotlib.pyplot as plt
    import edes.modules.detection.detection_utils as U
    W = res["windows"]
    if not W:
        raise ValueError("no fitted spectral windows")
    tm = np.array([(w["t0"] + w["t1"]) / 2 for w in W]) * 1e3
    run = S._as_run(res["rid"])
    m = S._events(run, [res["event"]])[0]
    from edes.utils.plotting import big_plt_font
    with plt.rc_context():
        if big_font:
            big_plt_font()           # restored when the context exits
        # one row per burst: its spectrum (left, all on one frequency axis)
        # and its time trace (right)
        fig = plt.figure(constrained_layout=True,
                         figsize=(spec_width + 6.0, 3.4 * len(W) + 3.4))
        gs = fig.add_gridspec(len(W) + 1, 2, width_ratios=[spec_width, 6.0],
                              height_ratios=[overview_h] + [3.4] * len(W))
        axo = fig.add_subplot(gs[0, :])
        axs, axt = [], []
        for k in range(len(W)):
            axs.append(fig.add_subplot(gs[k + 1, 0],
                                       sharex=axs[0] if axs else None,
                                       sharey=axs[0] if axs else None))
            axt.append(fig.add_subplot(gs[k + 1, 1],
                                       sharey=axt[0] if axt else None))
        for a in axs[:-1]:
            a.tick_params(labelbottom=False)

        # one spectrum per panel, all on the same frequency axis, each with
        # the background (grey) and its fit (black) behind it, and half the
        # drive frequency (red dashed)
        if show_drive:
            try:
                fd, on_d, dspans = _drive_half_at(run, m, res["sideband"],
                                                  tm * 1e-3)
            except (ValueError, KeyError, FileNotFoundError) as e:
                # no drive in this capture: draw everything else without it
                print(f"[plot_burst_windows] RID {res['rid']}: no drive — {e}")
                show_drive = False
        bgd = res["background"]
        dstyle = (dict(ls="none", marker=marker, ms=ms) if marker
                  else dict(lw=lw * 0.7))
        ff = np.linspace(min(bgd["f"].min(), *(w["f"].min() for w in W)),
                         max(bgd["f"].max(), *(w["f"].max() for w in W)),
                         n_curve)            # smooth grid for the fit curves
        bfit = U.hot_electron_noise_dbm(ff, *res["noise_params"],
                                        rbw=bgd.get("rbw", W[0]["rbw"]),
                                        **res["model_kw"])
        for k, (a, w) in enumerate(zip(axs, W)):
            _draw_spectrum(a, res, w, f"C{k % 10}", ff, bfit, dstyle,
                           fd[k] if show_drive else np.nan,
                           on_d[k] if show_drive else True, lw, k == 0)
            a.set_ylabel("Power (dBm)")
        axs[0].set_title(f"one spectrum per window (RBW {W[0]['rbw']/1e3:.0f} kHz, $T_e$ "
                         f"held at {res['Te_fixed']:g} K)", fontsize="medium")
        _legend_headroom(axs)
        axs[-1].set_xlabel("Frequency (MHz)")

        # the whole capture: where the windows sit and what the drive did
        bg = res["bg_w"]
        axo.plot(res["t"] * 1e3, res["p_w"] * 1e9, color="0.25", lw=lw * 0.5,
                 zorder=2, label=f"in-band power "
                 f"({np.median(np.diff(res['t']))*1e6:.3g} µs bins)")
        axo.axhline(bg * 1e9, color="k", ls=(0, (5, 2.5)), lw=lw, zorder=1.5,
                    label="background")
        if show_drive:
            for j, (u, v) in enumerate(dspans):
                axo.axvspan(u * 1e3, v * 1e3, color="tab:green", alpha=0.12,
                            lw=0, zorder=0,
                            label="drive on" if j == 0 else None)
        pmax = float(np.max(res["p_w"])) * 1e9
        for k, w in enumerate(W):
            axo.plot((w["t0"] + w["t1"]) / 2 * 1e3, pmax * 2.5, "v",
                     color=f"C{k % 10}", ms=8, zorder=3,
                     label="FFT windows" if k == 0 else None)
        axo.set(yscale="log", ylim=(bg * 1e9 / 5, pmax * 6),
                xlim=(res["t"][0] * 1e3, res["t"][-1] * 1e3),
                xlabel="Time (ms)", ylabel="Power (nW)",
                title=f"RID {res['rid']} ev {res['event']}: whole capture")
        axo.legend(fontsize="x-small", loc="upper right", ncol=4)
        axo.grid(True, alpha=0.4)

        # each burst in the time domain, at the band's own resolution
        bg = res["bg_w"]
        for k, (a, w) in enumerate(zip(axt, W)):
            col = f"C{k % 10}"
            t0, t1 = w["t0"] - pad_us * 1e-6, w["t1"] + pad_us * 1e-6
            npt = max(10, int(round((t1 - t0) / (fine_ns * 1e-9))))
            tr = S.band_power_trace(run, m, res["band_hz"], lo=res["lo_hz"],
                                    sideband=res["sideband"],
                                    tlim=(t0 * 1e3, t1 * 1e3), time_unit="ms",
                                    n_points=npt)
            x0 = w["t0"]
            xs, ys = (tr["t"] - x0) * 1e6, tr["p_w"] * 1e9
            a.plot(xs, ys, color=col, lw=lw * 0.6, alpha=0.85, zorder=2,
                   label=f"{fine_ns:g} ns bins")
            a.set_ylim(bg * 1e9 / 5, np.max(ys) * 3)
            # inset: this window's spike(s), from the first to the last bin
            # inside the window far above the background fluctuation
            inw = (xs >= 0) & (xs <= (w["t1"] - w["t0"]) * 1e6)
            hot = np.flatnonzero(inw & (ys > max(30 * bg * 1e9,
                                                 0.1 * np.max(ys[inw]))))
            if hot.size:
                z0, z1 = xs[hot[0]] - 1.0, xs[hot[-1]] + 2.0
                ins = a.inset_axes([0.10, 0.56, 0.36, 0.36])
                zk = (xs >= z0) & (xs <= z1)
                ins.plot(xs[zk], ys[zk], color=col, lw=lw * 0.8)
                ins.axhline(bg * 1e9, color="k", ls=(0, (5, 2.5)), lw=lw * 0.8)
                ins.set(xlim=(z0, z1), yscale="log")
                ins.tick_params(labelsize="x-small")
                ins.grid(True, alpha=0.4)
                ins.set_title("spikes", fontsize="x-small", pad=2)
                a.axvspan(z0, z1, ymin=0, ymax=0.04, color="0.3", lw=0)
            a.axhline(bg * 1e9, color="k", ls=(0, (5, 2.5)), lw=lw,
                      zorder=1.5, label="background")
            for u, v in w["segments"]:
                a.axvspan((u * 1e-3 - x0) * 1e6, (v * 1e-3 - x0) * 1e6,
                          color=col, alpha=0.12, lw=0, zorder=0,
                          label="FFT window" if u == w["segments"][0][0]
                          else None)
            a.set(yscale="log", xlim=((t0 - x0) * 1e6, (t1 - x0) * 1e6),
                  xlabel=f"Time from {w['t0']*1e3:.3f} ms (µs)",
                  title=f"burst at {w['t0']*1e3:.3f} ms")
            a.set_ylabel("In-band power (nW)")
            if k == 0:
                a.legend(fontsize="x-small", loc="upper right")
        for a in axt:
            a.grid(True, alpha=0.4)
    return fig


def _tau_text(d, tex=True):
    """the time constant(s) of a :func:`_fit_decay` result, in ns / µs"""
    def u(x, e):
        return (f"{x*1e9:.0f} ± {e*1e9:.0f} ns" if x < 1e-6
                else f"{x*1e6:.2f} ± {e*1e6:.2f} µs")
    t, t1, t2 = ((r"$\tau$", r"$\tau_1$", r"$\tau_2$") if tex
                 else ("tau", "tau1", "tau2"))
    if d["kind"] == "single":
        return f"{t} = {u(d['tau'], d['tau_err'])}"
    return (f"{t1} = {u(d['tau'], d['tau_err'])}, "
            f"{t2} = {u(d['tau_slow'], d['tau_slow_err'])}")


def _spike_decays(run, m, band, lo, sideband, w0, w1, bg, thr_x, prominence,
                  bin_ns, aic_margin):
    """the decay of every spike in [w0, w1] s: the in-band power in
    ``bin_ns`` bins, each peak above ``thr_x`` x ``bg`` (``prominence`` x
    above the dip before the next) fitted from the peak to that dip — or to
    w1 — by :func:`_fit_decay` (single vs double exponential into ``bg``)."""
    from scipy.signal import find_peaks
    tr = S.band_power_trace(run, m, band, lo=lo, sideband=sideband,
                            tlim=(w0 * 1e3, w1 * 1e3), time_unit="ms",
                            n_points=max(10, int(round((w1 - w0)
                                                       / (bin_ns * 1e-9)))))
    t, p = tr["t"], tr["p_w"]
    lp = np.log10(np.maximum(p, bg * 1e-2))
    pk, _ = find_peaks(np.r_[-np.inf, lp, -np.inf], height=np.log10(thr_x * bg),
                       prominence=np.log10(prominence),
                       distance=max(1, int(0.5e-6 / (bin_ns * 1e-9))))
    pk = pk - 1
    out = []
    for j, i0 in enumerate(pk):
        i1 = (i0 + int(np.argmin(lp[i0:pk[j + 1]])) if j + 1 < len(pk)
              else len(p))
        if i1 - i0 < 6:
            continue
        d = _fit_decay(t[i0:i1], p[i0:i1], bg, aic_margin)
        if d is not None:
            d["peak_w"] = float(p[i0])
            out.append(d)
    return out


def first_spike(rid, noise, event=1, tlim=(0, 100), thr_x=10.0,
                prominence=5.0, pre_us=1.5, post_us=6.0, span_mhz=30.0,
                rbw_khz=1000.0, lo_mhz=None, sideband=-1, Te_fixed=3000.0,
                tank_guard_mhz=2.0, n_restarts=60, model_kw=None,
                window_us=None, decay_bin_ns=50.0, aic_margin=6.0,
                quiet=False):
    """the FIRST spike of one capture, in its own FFT window, fitted like a
    window of :func:`analyze_bursts` (same background fit and model).

    The first 1 µs bin above ``thr_x`` x the background (the median) marks
    it; its peak is then found in 0.1 µs bins, and the window runs from
    ``pre_us`` before the peak to ``post_us`` after it — or to the dip before
    the next spike (``prominence`` x above that dip), whichever is first, so
    the window holds ONE spike. No start-up skip: a spike in the first µs of
    the record is kept. ``rbw_khz`` 1000 (1.5 µs FFT segments) leaves a few
    averages in a window of a few µs. ``window_us=(t0, t1)`` (µs into the
    record) sets the FFT window by hand instead — e.g. to pool several
    spikes into one spectrum. Every spike in the window then gets its decay
    fitted (:func:`_spike_decays`, ``decay_bin_ns`` bins, single vs double
    exponential by AIC with ``aic_margin``), in ``windows[0]["decays"]``.
    Returns a dict that
    :func:`plot_burst_windows` / :func:`plot_spikes` accept (one window)."""
    from scipy.signal import find_peaks
    model_kw = dict(model_kw or {})
    run = S._as_run(rid)
    m = S._events(run, [event])[0]
    lo = S.lo_hz(run, lo_mhz)
    span = float(span_mhz) * 1e6
    band = (lo - span / 2, lo + span / 2)
    n_pts = int(round((tlim[1] - tlim[0]) * 1e3))
    tr = S.band_power_trace(run, m, band, lo=lo, sideband=sideband,
                            tlim=tlim, time_unit="ms", n_points=n_pts)
    t, p = tr["t"], tr["p_w"]
    bg = float(np.median(p))
    hit = np.flatnonzero(p > thr_x * bg)
    if not hit.size:
        raise ValueError(f"RID {rid} ev {event}: nothing above {thr_x:g}x "
                         f"the background")
    t_hit = t[hit[0]]
    # the spike and the next one, at 0.1 µs
    z0 = max(t[0], t_hit - 3e-6)
    z1 = min(t[-1], t_hit + post_us * 1e-6 + 10e-6)
    fz = S.band_power_trace(run, m, band, lo=lo, sideband=sideband,
                            tlim=(z0 * 1e3, z1 * 1e3), time_unit="ms",
                            n_points=max(10, int(round((z1 - z0) / 1e-7))))
    tz, pz = fz["t"], fz["p_w"]
    lp = np.log10(np.maximum(pz, bg * 1e-2))
    pk, _ = find_peaks(np.r_[-np.inf, lp, -np.inf],
                       height=np.log10(thr_x * bg),
                       prominence=np.log10(prominence), distance=5)
    pk = pk - 1
    i_pk = pk[0] if pk.size else int(np.argmax(pz))
    t_pk = tz[i_pk]
    w0 = max(t[0], t_pk - pre_us * 1e-6)
    w1 = t_pk + post_us * 1e-6
    if pk.size > 1 and tz[pk[1]] < w1:
        w1 = tz[i_pk + int(np.argmin(lp[i_pk:pk[1]]))]
    if window_us is not None:
        w0, w1 = window_us[0] * 1e-6, window_us[1] * 1e-6
    f_b, d_b, spur, nf, b_rbw = _fit_background(
        noise, lo_mhz, rbw_khz, sideband, lo, span, tank_guard_mhz,
        n_restarts, model_kw)
    w = _fit_window(run, m, [(w0 * 1e3, w1 * 1e3)], lo, sideband, rbw_khz,
                    lo, span, f_b[spur], nf["popt"], Te_fixed, n_restarts,
                    model_kw)
    w.update(t0=w0, t1=w1, t_on=w1 - w0, t_peak=t_pk,
             peak_w=float(pz[i_pk]))
    w["decays"] = _spike_decays(run, m, band, lo, sideband, w0, w1, bg,
                                thr_x, prominence, decay_bin_ns, aic_margin)
    if not quiet:
        print(f"[first_spike] RID {rid} ev {event}: peak at "
              f"{t_pk*1e3:.4f} ms ({pz[i_pk]*1e9:.3g} nW, background "
              f"{bg*1e9:.3g} nW); window {w0*1e6:.2f}–{w1*1e6:.2f} µs "
              f"({(w1-w0)*1e6:.1f} µs): n "
              f"{w['n']:.3g} ± {w['n_err']:.2g}, fe {w['fz_MHz']:.2f} ± "
              f"{w['fz_err']:.2f} MHz, Qe {w['Qe']:.1f} ± {w['Qe_err']:.1f}, "
              f"rms {w['rms']:.2f} dB")
        for d in w["decays"]:
            print(f"    decay from {d['t0']*1e6:.2f} µs: {d['kind']} exp., "
                  + _tau_text(d, tex=False))
    return {"rid": rid, "event": event, "t": t, "p_w": p, "bg_w": bg,
            "band_hz": band, "lo_hz": lo, "sideband": sideband,
            "windows": [w], "noise": nf, "noise_params": nf["popt"],
            "model_kw": model_kw,
            "background": {"f": f_b, "p_dbm": d_b, "rbw": b_rbw},
            "Te_fixed": Te_fixed}


def plot_spikes(results, dec_samples=4, zoom_us=(-3.0, 8.0), show_drive=True,
                marker=".", ms=5, n_curve=2000, spec_width=9.0, big_font=True,
                lw=1.2):
    """one row per result of :func:`first_spike` (or the first window of any
    :func:`analyze_bursts` result): its spectrum in the format of
    :func:`plot_burst_windows` (left, shared frequency axis) | the spike in
    the time domain (right): in-band power averaged over only
    ``dec_samples`` ADC samples (4 = 7 ns at 553 MS/s, so the band-limited
    waveform itself is visible), ``zoom_us`` around the peak, the FFT window
    shaded, and every spike's decay fit (black; tau in the legend)."""
    import matplotlib.pyplot as plt
    import edes.modules.detection.detection_utils as U
    from edes.utils.plotting import big_plt_font
    with plt.rc_context():
        if big_font:
            big_plt_font()
        n = len(results)
        fig = plt.figure(constrained_layout=True,
                         figsize=(spec_width + 6.0, 3.4 * n + 0.6))
        gs = fig.add_gridspec(n, 2, width_ratios=[spec_width, 6.0])
        axs, axt = [], []
        for k in range(n):
            axs.append(fig.add_subplot(gs[k, 0],
                                       sharex=axs[0] if axs else None,
                                       sharey=axs[0] if axs else None))
            axt.append(fig.add_subplot(gs[k, 1],
                                       sharey=axt[0] if axt else None))
        for a in axs[:-1]:
            a.tick_params(labelbottom=False)
        dstyle = (dict(ls="none", marker=marker, ms=ms) if marker
                  else dict(lw=lw * 0.7))
        for k, res in enumerate(results):
            w, col = res["windows"][0], f"C{k % 10}"
            run = S._as_run(res["rid"])
            m = S._events(run, [res["event"]])[0]
            bgd = res["background"]
            ff = np.linspace(min(bgd["f"].min(), w["f"].min()),
                             max(bgd["f"].max(), w["f"].max()), n_curve)
            bfit = U.hot_electron_noise_dbm(ff, *res["noise_params"],
                                            rbw=bgd["rbw"], **res["model_kw"])
            tp = w.get("t_peak", (w["t0"] + w["t1"]) / 2)
            fd, on_d = np.nan, True
            if show_drive:
                try:
                    fdv, onv, _ = _drive_half_at(run, m, res["sideband"],
                                                 np.array([tp]))
                    fd, on_d = fdv[0], onv[0]
                except (ValueError, KeyError, FileNotFoundError) as e:
                    print(f"[plot_spikes] RID {res['rid']}: no drive — {e}")
            _draw_spectrum(axs[k], res, w, col, ff, bfit, dstyle, fd, on_d,
                           lw, k == 0,
                           label=f"RID {res['rid']} ev {res['event']}: "
                                 f"{w['t0']*1e6:.1f}–{w['t1']*1e6:.1f} µs")
            axs[k].set_ylabel("Power (dBm)")
            # the spike, barely decimated
            fs = S._capture_fs(run, m)
            t0, t1 = tp + zoom_us[0] * 1e-6, tp + zoom_us[1] * 1e-6
            t0 = max(t0, 0.0)
            npt = max(10, int(round((t1 - t0) * fs / max(1, dec_samples))))
            tr = S.band_power_trace(run, m, res["band_hz"], lo=res["lo_hz"],
                                    sideband=res["sideband"],
                                    tlim=(t0 * 1e3, t1 * 1e3),
                                    time_unit="ms", n_points=npt)
            a = axt[k]
            a.plot((tr["t"] - tp) * 1e6, tr["p_w"] * 1e9, color=col,
                   lw=lw * 0.6, zorder=2,
                   label=f"{dec_samples} samples / point "
                         f"({dec_samples / fs * 1e9:.1f} ns)")
            a.axhline(res["bg_w"] * 1e9, color="k", ls=(0, (5, 2.5)), lw=lw,
                      zorder=1.5, label="background")
            for j, d in enumerate(w.get("decays", [])):
                a.plot((d["curve_t"] - tp) * 1e6, d["curve_p"] * 1e9,
                       color="k", lw=lw * 1.6, zorder=3,
                       label=f"{d['kind']} exp.: " + _tau_text(d))
            a.axvspan((w["t0"] - tp) * 1e6, (w["t1"] - tp) * 1e6, color=col,
                      alpha=0.12, lw=0, zorder=0, label="FFT window")
            a.set(yscale="log", xlim=((t0 - tp) * 1e6, (t1 - tp) * 1e6),
                  ylabel="In-band power (nW)",
                  xlabel=f"Time from the peak at {tp*1e3:.4f} ms (µs)",
                  title=f"RID {res['rid']} ev {res['event']}: first spike")
            a.grid(True, alpha=0.4)
            a.legend(fontsize="xx-small", loc="upper right", framealpha=0.6,
                     handlelength=1.2, labelspacing=0.25, borderpad=0.3)
        top = max(np.nanmax(l.get_ydata()) for a in axt for l in a.get_lines()
                  if len(np.atleast_1d(l.get_ydata())) > 2)
        axt[0].set_ylim(top=top * 300)        # room for the legends
        axs[0].set_title(f"first spike of each capture (RBW "
                         f"{results[0]['windows'][0]['rbw']/1e3:.0f} kHz, "
                         f"$T_e$ held at {results[0]['Te_fixed']:g} K)",
                         fontsize="medium")
        _legend_headroom(axs)
        axs[-1].set_xlabel("Frequency (MHz)")
    return fig


def plot_full_spectra(res, noise, rbw_khz=1000.0, thr_x=10.0, pad_us=0.3,
                      fine_ns=40.0, zoom_us=3.0, show_drive=True, marker=None,
                      ms=3, spec_width=11.0, big_font=True, lw=1.2):
    """the FULL captured spectrum (LO ± fs/2, no fit) of every window of an
    :func:`analyze_bursts` result, each window first narrowed to its burst:
    from the first to the last ``fine_ns`` bin above ``thr_x`` x background,
    ``pad_us`` either side, and at least one FFT segment long (``rbw_khz``).

    One row per window: the spectrum (a line through every bin; ``marker``
    draws points instead) with the background run ``noise`` (black dashed,
    behind it) at the same RBW, the drive frequency (green dotted) and half
    of it (red dashed) | the burst in the time domain, ``zoom_us`` either side of the
    narrowed window, which is shaded. Returns the figure; the narrowed
    windows and spectra are in ``fig.spectra``."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font
    W = res["windows"]
    run = S._as_run(res["rid"])
    m = S._events(run, [res["event"]])[0]
    fs = S._capture_fs(run, m)
    lo, sb, bg = res["lo_hz"], res["sideband"], res["bg_w"]
    seg = S._ENBW.get("hann", 1.5) / (rbw_khz * 1e3)       # s per FFT segment
    bs = S.background_spectrum(noise, rbw_khz=rbw_khz, sideband=sb)
    rows = []
    for w in W:
        tr = S.band_power_trace(run, m, res["band_hz"], lo=lo, sideband=sb,
                                tlim=(w["t0"] * 1e3, w["t1"] * 1e3),
                                time_unit="ms",
                                n_points=max(10, int(round(
                                    (w["t1"] - w["t0"]) / (fine_ns * 1e-9)))))
        hot = np.flatnonzero(tr["p_w"] > thr_x * bg)
        if hot.size:
            a0 = tr["t"][hot[0]] - pad_us * 1e-6
            a1 = tr["t"][hot[-1]] + pad_us * 1e-6
        else:
            a0, a1 = w["t0"], w["t1"]
        if a1 - a0 < seg * 1.05:                 # at least one FFT segment
            c = (a0 + a1) / 2
            a0, a1 = c - seg * 0.525, c + seg * 0.525
        a0 = max(a0, 0.0)
        zs, fsz, _ = S.load_iq_windows(run, m, tlim=[(a0 * 1e3, a1 * 1e3)],
                                       time_unit="ms")
        sx = S.spectrum(zs, fsz, lo=lo, rbw_hz=rbw_khz * 1e3, sideband=sb,
                        quiet=True)
        del zs
        rows.append({"t0": a0, "t1": a1, "f": sx["f"],
                     "p_dbm": S.counts2_to_dbm(sx["p"]), "rbw": sx["rbw"],
                     "nseg": sx["nseg"]})
    fd = on_d = None
    if show_drive:
        try:
            fd, on_d, _ = _drive_half_at(run, m, sb, np.array(
                [(r["t0"] + r["t1"]) / 2 for r in rows]))
        except (ValueError, KeyError, FileNotFoundError) as e:
            print(f"[plot_full_spectra] no drive — {e}")
    with plt.rc_context():
        if big_font:
            big_plt_font()
        n = len(rows)
        fig = plt.figure(constrained_layout=True,
                         figsize=(spec_width + 5.5, 3.2 * n + 0.6))
        gs = fig.add_gridspec(n, 2, width_ratios=[spec_width, 5.5])
        axs, axt = [], []
        for k in range(n):
            axs.append(fig.add_subplot(gs[k, 0],
                                       sharex=axs[0] if axs else None,
                                       sharey=axs[0] if axs else None))
            axt.append(fig.add_subplot(gs[k, 1],
                                       sharey=axt[0] if axt else None))
        dstyle = (dict(ls="none", marker=marker, ms=ms) if marker
                  else dict(lw=lw * 0.7))
        for k, r in enumerate(rows):
            col = f"C{k % 10}"
            a = axs[k]
            a.plot(bs["f"] / 1e6, S.counts2_to_dbm(bs["p"]), color="k",
                   ls=(0, (5, 2.5)), lw=lw, zorder=1.8,
                   label=f"background (RID {noise})")
            a.plot(r["f"] / 1e6, r["p_dbm"], color=col, zorder=2,
                   label=f"{r['t0']*1e3:.4f}–{r['t1']*1e3:.4f} ms "
                         f"({(r['t1'] - r['t0'])*1e6:.1f} µs)", **dstyle)
            a.axvspan(*(np.array(res["band_hz"]) / 1e6), color="0.85",
                      zorder=0, lw=0,
                      label="band of the fits" if k == 0 else None)
            if fd is not None and np.isfinite(fd[k]):
                note = "" if on_d[k] else " (off: previous period)"
                a.axvline(2 * fd[k], color="darkgreen", ls=":", lw=lw * 1.2,
                          zorder=2.5,
                          label=rf"$f_\mathrm{{drive}}$ = {2*fd[k]:.2f} MHz"
                                + note)
                a.axvline(fd[k], color="tab:red", ls="--", lw=lw, zorder=2.5,
                          label=rf"$f_\mathrm{{drive}}/2$ = {fd[k]:.2f} MHz")
            a.legend(fontsize="xx-small", loc="upper right", framealpha=0.6,
                     handlelength=1.2, labelspacing=0.25, borderpad=0.3)
            a.set_ylabel("Power (dBm)")
            a.grid(True, alpha=0.4)
            # the burst in time, the narrowed window shaded
            t0, t1 = max(0.0, r["t0"] - zoom_us * 1e-6), r["t1"] + zoom_us * 1e-6
            tr = S.band_power_trace(run, m, res["band_hz"], lo=lo, sideband=sb,
                                    tlim=(t0 * 1e3, t1 * 1e3), time_unit="ms",
                                    n_points=max(10, int(round(
                                        (t1 - t0) / (fine_ns * 1e-9)))))
            a = axt[k]
            a.plot((tr["t"] - r["t0"]) * 1e6, tr["p_w"] * 1e9, color=col,
                   lw=lw * 0.6, zorder=2, label=f"{fine_ns:g} ns bins")
            a.axhline(bg * 1e9, color="k", ls=(0, (5, 2.5)), lw=lw, zorder=1.5,
                      label="background")
            a.axvspan(0, (r["t1"] - r["t0"]) * 1e6, color=col, alpha=0.15,
                      lw=0, zorder=0, label="FFT window")
            a.set(yscale="log", xlim=((t0 - r["t0"]) * 1e6,
                                      (t1 - r["t0"]) * 1e6),
                  ylabel="In-band power (nW)",
                  xlabel=f"Time from {r['t0']*1e3:.4f} ms (µs)")
            a.grid(True, alpha=0.4)
            if k == 0:
                a.legend(fontsize="xx-small", loc="upper right",
                         framealpha=0.6)
        for a in axs[:-1]:
            a.tick_params(labelbottom=False)
        _legend_headroom(axs)
        axs[0].set_title(f"RID {res['rid']} ev {res['event']}: full spectrum "
                         f"of each burst, no fit (RBW {rows[0]['rbw']/1e3:.0f}"
                         f" kHz)", fontsize="medium")
        axs[-1].set_xlabel("Frequency (MHz)")
    fig.spectra = rows
    return fig


def _rf_square_bb(z, fs, t0, lo, src_hz):
    """the square of the real RF signal in ``src_hz``, mapped back onto the
    capture's complex baseband (conjugate DDC, sideband -1): what a
    second-order nonlinearity (mixer / amplifier / AM detector) acting on that
    band would add to the record. Every product f1 - f2 and f1 + f2 lands
    where the ADC would have put a real tone at that RF frequency."""
    xs = S.band_filter(z, fs, src_hz, lo=lo, sideband=-1)
    ph = np.exp(2j * np.pi * lo * (t0 + np.arange(len(xs)) / fs))
    sq = np.real(np.conj(xs) * ph) ** 2      # real RF waveform, squared
    return np.conj(sq) * ph, len(xs)


def lowfreq_check(res, noise=None, lf_bands=((17.5, 21.5), (29.0, 36.0),
                                             (53.0, 57.0)),
                  src_mhz=(130.0, 215.0), main_mhz=(168.0, 186.0),
                  empty_mhz=(80.0, 95.0), ref_us=(60.0, 20.0),
                  min_win_us=10.0, rbw_khz=200.0, sub_mhz=0.5,
                  trace_window=None, bin_us=0.5, trace_us=25.0, big_font=True,
                  lw=1.2):
    """Are the low-frequency lines that rise during the bursts of an
    :func:`analyze_bursts` result a MODULATION product of the main signal?

    If the main line (carrier f_c) were amplitude modulated at f_m, the
    modulation would show as sidebands at f_c ± f_m; a line AT f_m only
    appears when a second-order nonlinearity (square law) demodulates it,
    and that line is then phase-locked to the carrier–sideband beat. Two
    tests:

    1. spectra: every window of at least ``min_win_us`` pooled (burst), the
       same windows ``ref_us`` = (start, end) µs before each burst pooled
       (pre-burst: same drive state, no burst) and the ``noise`` run; the
       burst-minus-pre-burst excess, with the sideband positions
       f_c ± f_m marked for each low-frequency line.
    2. coherence: the real RF waveform of ``src_mhz`` (carrier, hump and any
       sidebands) is squared and compared, in ``sub_mhz`` slices, with the
       measured signal in each of ``lf_bands``. The fraction of the measured
       power it explains is what a square-law / AM-detector mechanism could
       account for — with ONE free complex gain per slice, so it is an upper
       bound; the chance level for the same amount of data is drawn too.

    Plus the power vs time, ``trace_us`` either side of the peak of one burst
    (searched in ``trace_window`` (t0, t1) ms; default around the strongest
    window), in ``main_mhz``, the low bands and a line-free ``empty_mhz``
    band, each relative to its median over the searched stretch.

    Returns ``{"fig_spec", "fig_coh", "f", "p_burst", "p_pre", "p_bg",
    "coh": {band: (explained_burst, chance_burst, explained_pre,
    chance_pre, P_pre/P_burst)}, "f_hump"}``."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font
    run = S._as_run(res["rid"])
    m = S._events(run, [res["event"]])[0]
    lo = res["lo_hz"]
    W = [(w["t0"] * 1e3, w["t1"] * 1e3) for w in res["windows"]
         if w["t1"] - w["t0"] >= min_win_us * 1e-6]
    if not W:
        raise ValueError(f"no window is {min_win_us} us long")
    R = [(a - ref_us[0] * 1e-3, a - ref_us[1] * 1e-3) for a, _ in W]

    def _spec(tl):
        zs, fs, _ = S.load_iq_windows(run, m, tlim=tl, time_unit="ms")
        return S.spectrum(zs, fs, lo=lo, rbw_hz=rbw_khz * 1e3, quiet=True)
    sb, sr = _spec(W), _spec(R)
    f = sb["f"] / 1e6
    p_bg = None
    if noise is not None:
        bs = S.background_spectrum(noise, rbw_khz=sb["rbw"] / 1e3)
        p_bg = np.interp(sb["f"], bs["f"], bs["p"])
    ex = 10 * np.log10(sb["p"] / sr["p"])
    k = (f > 176.5) & (f < 190)                    # the hump: burst excess
    e = np.clip(sb["p"][k] - sr["p"][k], 0, None)  # above the tank peak
    f_hump = float((f[k] * e).sum() / e.sum())

    # --- square-law coherence, slice by slice
    def _coh(tl, band):
        zs, fs, t0s = S.load_iq_windows(run, m, tlim=tl, time_unit="ms")
        ed = np.arange(band[0], band[1] + 1e-9, sub_mhz)
        c = np.zeros(len(ed) - 1, complex)
        px, py = np.zeros(len(ed) - 1), np.zeros(len(ed) - 1)
        T = 0.0
        for z, t0 in zip(zs, t0s):
            z = z.astype(np.complex128)
            y, n = _rf_square_bb(z, fs, t0, lo,
                                 (src_mhz[0] * 1e6, src_mhz[1] * 1e6))
            for i in range(len(ed) - 1):
                b = (ed[i] * 1e6, ed[i + 1] * 1e6)
                yb = S.band_filter(y, fs, b, lo=lo, sideband=-1)
                xb = S.band_filter(z[:n], fs, b, lo=lo, sideband=-1)
                j = min(len(yb), len(xb))
                c[i] += np.vdot(yb[:j], xb[:j])
                px[i] += np.vdot(xb[:j], xb[:j]).real
                py[i] += np.vdot(yb[:j], yb[:j]).real
            T += len(z) / fs
        # E|coh|^2 for unrelated signals ~ 1 / (independent samples per slice)
        return ((np.abs(c) ** 2 / py).sum() / px.sum(),
                1.0 / (T * sub_mhz * 1e6), px.sum() / T)
    coh = {}
    for band in lf_bands:
        xb, cb, pb_ = _coh(W, band)
        xr, cr, pr_ = _coh(R, band)
        coh[band] = (xb, cb, xr, cr, pr_ / pb_)

    # --- power vs time around one burst
    if trace_window is None:
        w0 = max(res["windows"], key=lambda w: w.get("n", 0) or 0)
        c0 = (w0["t0"] + w0["t1"]) / 2 * 1e3
        trace_window = (c0 - 0.08, c0 + 0.06)
    zs, fs, t0s = S.load_iq_windows(run, m, tlim=[trace_window],
                                    time_unit="ms")
    z, t0 = zs[0].astype(np.complex128), t0s[0]
    kb = max(1, int(fs * bin_us * 1e-6))
    tr = {}
    for lab, b in ([(f"{main_mhz[0]:g}–{main_mhz[1]:g} MHz (main line)",
                     main_mhz)]
                   + [(f"{b[0]:g}–{b[1]:g} MHz", b) for b in lf_bands]
                   + [(f"{empty_mhz[0]:g}–{empty_mhz[1]:g} MHz (no line)",
                       empty_mhz)]):
        y = np.abs(S.band_filter(z, fs, (b[0] * 1e6, b[1] * 1e6), lo=lo,
                                 sideband=-1)) ** 2
        n = len(y) // kb * kb
        tr[lab] = y[:n].reshape(-1, kb).mean(1)
    tt = (t0 + (np.arange(len(next(iter(tr.values())))) + 0.5) * kb / fs) * 1e3
    tr = {lab: y / np.median(y) for lab, y in tr.items()}   # quiet = 1
    tpk = tt[np.argmax(next(iter(tr.values())))]
    show = np.abs(tt - tpk) <= trace_us * 1e-3

    with plt.rc_context():
        if big_font:
            big_plt_font()
        lf_c = [(b[0] + b[1]) / 2 for b in lf_bands]
        cols = ["tab:orange", "tab:green", "tab:purple", "tab:brown"]

        fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                                     constrained_layout=True)
        if p_bg is not None:
            a1.plot(f, 10 * np.log10(p_bg), color="k", ls=(0, (5, 2.5)),
                    lw=lw * 1.6, zorder=1, label=f"background RID {noise}")
        a1.plot(f, 10 * np.log10(sr["p"]), color="tab:cyan", lw=lw, zorder=2,
                label=f"pre-burst ({ref_us[0]:g}–{ref_us[1]:g} µs before)")
        a1.plot(f, 10 * np.log10(sb["p"]), color="tab:blue", lw=lw, zorder=3,
                label=f"bursts ({len(W)} windows ≥ {min_win_us:g} µs)")
        a2.plot(f, ex, color="tab:blue", lw=lw)
        a2.axhline(0, color="k", lw=lw)
        for a in (a1, a2):
            a.axvline(f_hump, color="tab:red", lw=lw, ls="-", alpha=0.7)
            for fc, col, b in zip(lf_c, cols, lf_bands):
                a.axvspan(*b, color=col, alpha=0.18, lw=0)
                for s in (-1, 1):
                    a.axvline(f_hump + s * fc, color=col, ls=":", lw=lw * 1.3)
            a.grid(True, alpha=0.4)
        a2.text(f_hump, a2.get_ylim()[1], f" hump {f_hump:.1f}", color="tab:red",
                va="top", fontsize="small")
        for fc, col in zip(lf_c, cols):
            a2.text(fc, a2.get_ylim()[1], f"{fc:g}", color=col, ha="center",
                    va="top", fontsize="small")
        a1.set_ylabel("Power (dB re 1 count²)")
        a1.legend(fontsize="small", loc="lower right")
        a1.set_title(f"RID {res['rid']} ev {res['event']}: shaded = low-"
                     f"frequency lines f_m; dotted = where AM sidebands "
                     f"f_hump ± f_m would sit (RBW {sb['rbw']/1e3:.0f} kHz)",
                     fontsize="medium")
        a2.set_ylabel("Burst − pre-burst (dB)")
        a2.set_xlabel("RF frequency (MHz)")
        a2.set_xlim(0, src_mhz[1] + 10)

        fig2, (b1, b2) = plt.subplots(1, 2, figsize=(15, 5.5),
                                      constrained_layout=True,
                                      gridspec_kw={"width_ratios": [1.5, 1]})
        for (lab, y), col in zip(tr.items(),
                                 ["tab:blue"] + cols[:len(lf_bands)] + ["0.3"]):
            b1.semilogy((tt[show] - tpk) * 1e3, y[show], color=col, lw=lw,
                        ls="--" if "no line" in lab else "-", label=lab)
        b1.set_xlabel(f"Time from the burst peak at {tpk:.4f} ms (µs)")
        b1.set_ylabel("Band power / its median")
        b1.legend(fontsize="x-small", loc="upper left")
        b1.grid(True, alpha=0.4)
        b1.set_title(f"power vs time ({bin_us:g} µs bins)", fontsize="medium")
        x = np.arange(len(lf_bands))
        induced = [1 - coh[b][4] for b in lf_bands]
        b2.bar(x - 0.27, induced, 0.27, color="0.75",
               label="burst-induced share of the band power")
        b2.bar(x, [coh[b][0] for b in lf_bands], 0.27, color="tab:blue",
               label="explained by (main band)² — bursts")
        b2.bar(x + 0.27, [coh[b][2] for b in lf_bands], 0.27,
               color="tab:cyan", label="explained by (main band)² — pre-burst")
        for i, b in enumerate(lf_bands):
            for dx, ch in ((0, coh[b][1]), (0.27, coh[b][3])):
                b2.plot([i + dx - 0.13, i + dx + 0.13], [ch, ch], color="k",
                        lw=lw * 1.6)
        b2.plot([], [], color="k", lw=lw * 1.6,
                label=f"chance level (~{coh[lf_bands[0]][1]:.3f})")
        b2.set_xticks(x, [f"{b[0]:g}–{b[1]:g}\nMHz" for b in lf_bands])
        b2.set_ylabel("Fraction of band power")
        b2.set_ylim(0, 1)
        b2.legend(fontsize="x-small", loc="upper right")
        b2.set_title(f"square-law test ({src_mhz[0]:g}–{src_mhz[1]:g} MHz "
                     f"squared)", fontsize="medium")
    return {"fig_spec": fig, "fig_coh": fig2, "f": f, "p_burst": sb["p"],
            "p_pre": sr["p"], "p_bg": p_bg, "coh": coh, "f_hump": f_hump,
            "trace": {"t": tt, **tr}}


def _burst_windows(t, p, thr, dt, skip_us, merge_us, min_on_us, pad_us):
    """(a, b) [s] of every stretch of ``p`` above ``thr``: gaps shorter than
    ``merge_us`` merged, stretches shorter than ``min_on_us`` dropped, the
    first ``skip_us`` of the capture ignored, ``pad_us`` added either side
    (clipped to the capture and to half the gap to the neighbours)."""
    hot = p > thr
    hot[:int(np.searchsorted(t, t[0] + skip_us * 1e-6))] = False
    edges = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0]))
    segs = []
    for a, b in zip(edges[::2], edges[1::2]):
        if segs and (a - segs[-1][1]) * dt < merge_us * 1e-6:
            segs[-1][1] = b
        else:
            segs.append([a, b])
    segs = [(t[a] - dt / 2, t[b - 1] + dt / 2) for a, b in segs
            if (b - a) * dt >= min_on_us * 1e-6]
    out = []
    for k, (a, b) in enumerate(segs):
        lo = segs[k - 1][1] if k else t[0] - dt / 2
        hi = segs[k + 1][0] if k + 1 < len(segs) else t[-1] + dt / 2
        out.append((max(a - pad_us * 1e-6, (a + lo) / 2),
                    min(b + pad_us * 1e-6, (b + hi) / 2)))
    return out


def _oob_excess(run, m, w0, w1, r0, r1, lo, sideband, band, guard_hz,
                rbw_khz, f_max_hz=None):
    """out-of-band power the burst adds: the Welch spectra of the burst window
    [w0, w1] and of an equally long reference stretch [r0, r1] s of the same
    capture (same drive state, same spurs; both on the same FFT segment
    length), and their difference summed over every bin outside ``band``
    widened by ``guard_hz`` (and at or below ``f_max_hz`` RF, if given) — an
    unbiased total [W], so it scatters around 0 when nothing is excited. Returns ``{"oob_w", "ref_w" (the reference's
    own out-of-band power), "in_w", "in_ref_w" (the in-band power of the
    window and of the reference), "f_max" (strongest excited bin), "rbw",
    "f", "p", "p_ref" (counts² per RBW bin), "nseg"}``."""
    enbw = S._ENBW["hann"]
    zb, fs, _ = S.load_iq_windows(run, m, tlim=[(w0 * 1e3, w1 * 1e3)],
                                  time_unit="ms")
    zr, _, _ = S.load_iq_windows(run, m, tlim=[(r0 * 1e3, r1 * 1e3)],
                                 time_unit="ms")
    n = min(len(zb[0]), len(zr[0]))
    rbw = max(rbw_khz * 1e3, enbw * fs / n)          # one segment must fit
    kw = dict(lo=lo, rbw_hz=rbw, sideband=sideband, quiet=True)
    sb = S.spectrum([zb[0][:n]], fs, **kw)
    sr = S.spectrum([zr[0][:n]], fs, **kw)
    f = sb["f"]
    out = (f < band[0] - guard_hz) | (f > band[1] + guard_hz)
    if f_max_hz is not None:
        out &= f <= f_max_hz
    inb = (f >= band[0]) & (f <= band[1])
    # power per RBW bin -> power: the bins are ENBW x finer than the RBW
    ex = S.counts2_to_w(sb["p"] - sr["p"]) / enbw
    k = np.flatnonzero(out)[np.argmax(ex[out])]
    return {"oob_w": float(ex[out].sum()),
            "ref_w": float(S.counts2_to_w(sr["p"][out]).sum() / enbw),
            "in_w": float(S.counts2_to_w(sb["p"][inb]).sum() / enbw),
            "in_ref_w": float(S.counts2_to_w(sr["p"][inb]).sum() / enbw),
            "f_max": float(f[k]), "rbw": sb["rbw"], "f": f, "p": sb["p"],
            "p_ref": sr["p"], "nseg": sb["nseg"]}


def _print_burst_summary(rows, groups, thr_db, quiet_oob_db=None):
    """the closing lines of :func:`burst_summary`"""
    n_ev = sum(len(cap) for _, _, cap in groups)
    print(f"[burst_summary] {len(rows)} bursts above +{thr_db:g} dB in "
          f"{n_ev} events of {len(groups)} runs")
    # per run, only the events holding bursts with out-of-band power <= 0
    # (nothing above the reference); their burst indices in ()
    print("  events with bursts of out-of-band power <= 0:")
    for rid, lab, cap in groups:
        n = sum(k for _, k in cap)
        evs = []
        for ev, k in cap:
            q = [r["idx"] for r in rows if (r["rid"], r["event"]) == (rid, ev)
                 and r["oob_w"] <= 0]
            if q:
                evs.append(f"ev {ev}: {len(q)} of {k} "
                           f"(#{', #'.join(map(str, q))})")
        print(f"  {lab}: {n} burst{'s' * (n != 1)} — "
              + (", ".join(evs) if evs else "none"))
    if not rows:
        return
    def med(key, scale, unit):
        v = np.array([r[key] for r in rows], float) * scale
        v = v[np.isfinite(v)]
        if not v.size:
            return "none"
        return (f"median {np.median(v):.3g} {unit} "
                f"({np.min(v):.3g} to {np.max(v):.3g}, {v.size} bursts)")
    print(f"  in-band peak above bg: {med('amp_w', 1e9, 'nW')}")
    print(f"  tau:                   {med('tau', 1e6, 'µs')}")
    print(f"  out-of-band power:     {med('oob_w', 1e9, 'nW')}")
    if quiet_oob_db is not None:
        q = [r["idx"] for r in rows if r["oob_db"] <= quiet_oob_db]
        print(f"  {len(q)} bursts with out-of-band power <= +{quiet_oob_db:g}"
              f" dB over the reference" + (f": #{', #'.join(map(str, q))}"
                                            if q else ""))


def runs_of_kind(rids, kind="FeedbackWithRFSoCTTL"):
    """the RIDs among ``rids`` (an iterable, or ``(first, last)`` inclusive)
    whose ARTIQ experiment class is ``kind`` — from the h5 file name
    ``<rid>-<class>.h5``, so a ``...Scans`` parent or a tip sweep is left
    out. RIDs without an h5 file are skipped."""
    import os
    if isinstance(rids, tuple) and len(rids) == 2:
        rids = range(rids[0], rids[1] + 1)
    out = []
    for rid in rids:
        try:
            h = C._find_h5(rid)
        except (FileNotFoundError, OSError, ValueError):
            continue
        if os.path.basename(h).endswith(f"-{kind}.h5"):
            out.append(rid)
    return out


def burst_summary(rids, events=None, tlim=(0, 100), span_mhz=30.0,
                  band_mhz=None, lo_mhz=None, sideband=-1, thr_db=10.0,
                  dt_us=1.0, skip_us=10.0, merge_us=10.0, min_on_us=1.0,
                  pad_us=2.0, tail_us=0.5, bin_ns=50.0, rbw_khz=1000.0,
                  guard_mhz=2.0, oob_fmax_mhz=300.0, ref_gap_us=5.0,
                  big_font=True, lw=1.2,
                  figsize=(13, 9), log_y=True, quiet_oob_db=0.1,
                  quiet_max=12, tip_label=True, quiet=False):
    """every burst of every capture of the runs ``rids``, summarised.

    For each capture (``events``: an int or list, default all):

    1. **Bursts**: the in-band power (``band_mhz``, default LO ±
       ``span_mhz``/2) in ``dt_us`` bins over ``tlim`` (ms); background = its
       median; a burst is a stretch above background + ``thr_db`` dB, gaps
       shorter than ``merge_us`` merged, shorter than ``min_on_us`` dropped,
       the first ``skip_us`` (start-up transient) ignored. Its window runs
       ``pad_us`` beyond the first and last bin above threshold; it is then
       tightened in ``bin_ns`` bins (3-bin smoothed) to start right at the
       rising edge — the last bin before the peak still below threshold —
       and to end ``tail_us`` after the power has fallen back below
       threshold. A burst already on at the window start keeps that start.
       This tightened window is the one Fourier transformed.
    2. **Amplitude**: the peak in-band power above background in the window,
       in ``bin_ns`` bins (the same for every burst, so they compare).
    3. **tau**: a single exponential into the background from the peak to the
       window end, in the same bins, fitted in log power
       (:func:`_fit_decay`); NaN when undetermined (error > tau) — e.g. a
       window holding several spikes of similar height.
    4. **Out-of-band power**: the full captured spectrum (LO ± fs/2,
       ``rbw_khz``, coarsened if the window is shorter than one FFT segment)
       of the window minus that of an equally long reference stretch ending
       ``ref_gap_us`` before it (after it if no burst-free room before),
       summed over everything outside the band ± ``guard_mhz`` and at or
       below ``oob_fmax_mhz`` RF (None: no cap; the default 300 MHz leaves
       out the added drive above 300 MHz) [W]. When
       bursts are packed, the nearest burst-free stretch further out is used.
       A burst whose in-band power in this spectrum is not ``thr_db`` dB
       above the reference's is dropped (from the returned bursts and from
       every figure); one without a spectrum (no reference) is kept.

    One figure, three panels sharing the x axis — the burst index, running
    over all captures of all runs in order (1-based): in-band amplitude,
    out-of-band power, tau. One colour per capture; the legend (outside, to
    the right) names each run with its scan parameters and number of
    captures in (), then its captures with their burst counts. ``log_y``:
    the in-band and out-of-band panels on a log axis (symlog for the
    out-of-band power, which can be < 0); False: linear. tau is always log.

    ``quiet_oob_db``: the bursts whose out-of-band power is at most this
    many dB above the reference's (``oob_db``; nothing excited out of band)
    get a second figure, :func:`plot_quiet_bursts` (at most ``quiet_max``
    of them, strongest first); None: no second figure.

    ``tip_label``: add the field-emission tip's voltages to each run's
    legend entry, "tip (+FET_V_fixed/-FET_V_nominal)" (ARTIQ arguments).

    ``quiet``: print only the closing summary (bursts per run and capture,
    medians of the amplitude, tau and out-of-band power), not the
    per-capture lines and the band filter's notes.

    Returns ``{"bursts": [dicts: idx, rid, event, t0, t1, t_peak, amp_w,
    bg_w, tau, tau_err, oob_w, oob_db, f_oob_max, in_db, rbw, spec, ...],
    "fig",
    "fig_quiet" (None if no such burst)}`` (s, W, Hz)."""
    import contextlib
    import io
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.ndimage import uniform_filter1d
    from edes.utils.plotting import big_plt_font
    rids = [rids] if np.isscalar(rids) else list(rids)
    rows, groups = [], []          # groups: (rid, label, [(event, n)])
    n_drop = 0                     # bursts dropped on the in-band spectrum
    # quiet: everything printed while the captures are read (per-capture
    # lines, the band filter's notes) is swallowed; only the summary at the
    # end is printed
    mute = (contextlib.redirect_stdout(io.StringIO()) if quiet
            else contextlib.nullcontext())
    with mute:
        for rid in rids:
            run = S._as_run(rid)
            lo = S.lo_hz(run, lo_mhz)
            band = (tuple(float(x) * 1e6 for x in band_mhz) if band_mhz
                    else (lo - span_mhz * 5e5, lo + span_mhz * 5e5))
            evs = S._events(run, events)
            cap = []
            for m in evs:
                ev = C._event_number(m.get("npz"))
                n_pts = int(round((tlim[1] - tlim[0]) * 1e3 / dt_us))
                tr = S.band_power_trace(run, m, band, lo=lo, sideband=sideband,
                                        tlim=tlim, time_unit="ms", n_points=n_pts)
                t, p = tr["t"], tr["p_w"]
                dt = float(np.median(np.diff(t)))
                bg = float(np.median(p))
                thr = bg * 10 ** (thr_db / 10)
                wins = _burst_windows(t, p, thr, dt, skip_us, merge_us, min_on_us,
                                      pad_us)
                busy = [(a - ref_gap_us * 1e-6, b + ref_gap_us * 1e-6)
                        for a, b in wins]
                n_kept = 0
                for w0, w1 in wins:
                    # 2.-3. amplitude and decay, in bin_ns bins
                    L = w1 - w0
                    nb = max(10, int(round(L / (bin_ns * 1e-9))))
                    ft = S.band_power_trace(run, m, band, lo=lo,
                                            sideband=sideband,
                                            tlim=(w0 * 1e3, w1 * 1e3),
                                            time_unit="ms", n_points=nb)
                    tt, pp = ft["t"], ft["p_w"]
                    i0 = int(np.argmax(pp))
                    # tighten the window: from the rising edge (the last
                    # bin before the peak where the 3-bin-smoothed power is
                    # still below threshold) to tail_us after it has
                    # fallen back below threshold. No edge in the window
                    # (the burst was already on): keep its start.
                    ps = uniform_filter1d(pp, 3, mode="nearest")
                    lo_b = np.flatnonzero(ps[:i0 + 1] < thr)
                    hi_b = np.flatnonzero(ps[i0:] < thr)
                    db = (tt[1] - tt[0]) if len(tt) > 1 else bin_ns * 1e-9
                    if lo_b.size:
                        w0 = tt[lo_b[-1]] + db / 2
                    if hi_b.size:
                        w1 = min(w1, tt[i0 + hi_b[0]] - db / 2
                                 + tail_us * 1e-6)
                    keep = (tt >= w0) & (tt <= w1)
                    tt, pp = tt[keep], pp[keep]
                    i0 = int(np.argmax(pp))
                    L = w1 - w0
                    d = (_fit_decay(tt[i0:], pp[i0:], bg, aic_margin=np.inf)
                         if len(tt) - i0 >= 5 else None)
                    if d is not None and not d["tau_err"] < d["tau"]:
                        d = None                         # undetermined
                    # 4. out-of-band power against a burst-free reference stretch
                    def clean(r1):        # [r1 - L, r1] inside, burst-free
                        return (r1 - L >= t[0] and r1 <= t[-1] and not any(
                            a < r1 and b > r1 - L for a, b in busy))
                    # the nearest burst-free stretch: just before, just after,
                    # then stepping outward
                    g = ref_gap_us * 1e-6
                    cand = [w0 - g, w1 + g + L]
                    for j in range(1, int((t[-1] - t[0]) / L) + 1):
                        cand += [w0 - g - j * L, w1 + g + (j + 1) * L]
                    r1 = next((c for c in cand if clean(c)), None)
                    ox = None
                    if r1 is not None:
                        try:
                            ox = _oob_excess(
                                run, m, w0, w1, r1 - L, r1, lo, sideband, band,
                                guard_mhz * 1e6, rbw_khz,
                                None if oob_fmax_mhz is None
                                else oob_fmax_mhz * 1e6)
                        except ValueError as e:
                            print(f"[burst_summary] RID {rid} ev {ev} "
                                  f"{w0*1e3:.4f} ms: no spectrum — {e}")
                    # the in-band power of the full spectrum must be thr_db
                    # over the reference's (background), else the burst goes
                    if ox is not None:
                        in_db = 10 * np.log10(max(
                            ox["in_w"] / ox["in_ref_w"], 1e-12)) \
                            if ox["in_ref_w"] > 0 else np.inf
                        if not in_db >= thr_db:
                            n_drop += 1
                            print(f"[burst_summary] RID {rid} ev {ev} "
                                  f"{w0*1e3:.4f} ms: dropped, in-band "
                                  f"spectrum only +{in_db:.2f} dB over the "
                                  f"reference")
                            continue
                    n_kept += 1
                    rows.append({"idx": len(rows) + 1, "rid": rid, "event": ev,
                                 "t0": w0, "t1": w1, "t_peak": float(tt[i0]),
                                 "amp_w": float(pp[i0] - bg), "bg_w": bg,
                                 "tau": d["tau"] if d else np.nan,
                                 "tau_err": d["tau_err"] if d else np.nan,
                                 "oob_w": ox["oob_w"] if ox else np.nan,
                                 # out-of-band power over the reference's,
                                 # in dB: 0 = nothing excited
                                 "oob_db": (10 * np.log10(max(
                                     1 + ox["oob_w"] / ox["ref_w"], 1e-12))
                                     if ox else np.nan),
                                 "f_oob_max": ox["f_max"] if ox else np.nan,
                                 "in_db": in_db if ox else np.nan,
                                 "rbw": ox["rbw"] if ox else np.nan,
                                 "spec": ox, "t_ref": (r1 - L, r1)
                                 if ox else None, "lo_hz": lo,
                                 "band_hz": band, "sideband": sideband,
                                 "decay": d})
                cap.append((ev, n_kept))
                print(f"[burst_summary] RID {rid} ev {ev}: background "
                      f"{bg*1e9:.3g} nW, {n_kept} bursts above "
                      f"+{thr_db:g} dB ({len(wins) - n_kept} dropped on "
                      f"the spectrum)")
            lab = S.scan_label(run)
            a = run.get("args") or {}
            if tip_label and a.get("FET_V_fixed") is not None \
                    and a.get("FET_V_nominal") is not None:
                lab += ((", " if lab else "")
                        + f"tip (+{float(a['FET_V_fixed']):g}/"
                          f"-{float(a['FET_V_nominal']):g})")
            groups.append((rid, f"RID {rid} ({len(evs)} events)"
                           + (f": {lab}" if lab else ""), cap))

    # one colour per capture, grey left out so no capture reads as background
    pal = [c for c in (plt.get_cmap("tab10").colors
                       + plt.get_cmap("Dark2").colors)
           if not np.allclose(c[0], c[1:], atol=0.02)]
    keys = [(rid, ev) for rid, _, cap in groups for ev, _ in cap]
    col = {k: pal[i % len(pal)] for i, k in enumerate(keys)}
    upright = False
    with plt.rc_context():
        if big_font:
            big_plt_font()
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=figsize,
                                height_ratios=[1, 1.3, 1],
                                constrained_layout=True)
        if rows:
            x = np.array([r["idx"] for r in rows])
            for (rid, ev) in keys:
                s = np.array([(r["rid"], r["event"]) == (rid, ev)
                              for r in rows])
                if not s.any():
                    continue
                c = col[(rid, ev)]
                R = [r for r, k in zip(rows, s) if k]
                axs[0].plot(x[s], [r["amp_w"] * 1e9 for r in R], "o",
                            color=c, ms=7)
                axs[1].plot(x[s], [r["oob_w"] * 1e9 for r in R], "o",
                            color=c, ms=7)
                axs[2].errorbar(x[s], [r["tau"] * 1e6 for r in R],
                                yerr=[r["tau_err"] * 1e6 for r in R],
                                fmt="o", color=c, ms=7, lw=lw, capsize=2)
            # run boundaries
            first = {}
            for r in rows:
                first.setdefault(r["rid"], r["idx"])
            # many runs: their labels stand upright so they do not overlap
            upright = len(first) > 6
            for rid, i in first.items():
                for a in axs:
                    a.axvline(i - 0.5, color="0.3", lw=lw * 0.8, ls=":",
                              zorder=0)
                axs[0].annotate(f"{rid}" if upright else f"RID {rid}",
                                (i - 0.5 if upright else i - 0.4, 1),
                                xycoords=("data", "axes fraction"),
                                va="bottom", ha="center" if upright else "left",
                                rotation=90 if upright else 0,
                                fontsize="xx-small" if upright else "x-small")
            tau = np.array([r["tau"] for r in rows]) * 1e6
            if np.isfinite(tau).any():
                axs[2].set_ylim(np.nanmin(tau) / 2, np.nanmax(tau) * 2)
            oob = np.array([r["oob_w"] for r in rows]) * 1e9
            fin = np.abs(oob[np.isfinite(oob) & (oob != 0)])
            if fin.size and log_y:
                # linear within ±lt (the decade of the median |power|),
                # stretched to two decades' height so 0, ±lt and the decades
                # beyond are evenly spaced and no label crowds another
                lt = 10.0 ** np.floor(np.log10(np.median(fin)))
                axs[1].set_yscale("symlog", linthresh=lt, linscale=2)
                lo_y = min(-2 * lt, np.nanmin(oob) * 1.6)
                hi_y = max(2 * lt, np.nanmax(oob) * 1.6)
                axs[1].set_ylim(lo_y, hi_y)
                dec = [lt * 10 ** k for k in range(0, 12)]
                axs[1].set_yticks([-d for d in dec if -d >= lo_y][::-1] + [0]
                                  + [d for d in dec if d <= hi_y])
                axs[1].yaxis.set_minor_locator(
                    mpl.ticker.SymmetricalLogLocator(linthresh=lt, base=10,
                                                     subs=range(2, 10)))
            axs[1].axhline(0, color="k", ls=(0, (5, 2.5)), lw=lw, zorder=0)
        axs[0].set(yscale="log" if log_y else "linear", ylabel="In-band peak\nabove bg (nW)")
        axs[1].set(ylabel="Out-of-band\npower (nW)")
        axs[2].set(yscale="log", ylabel=r"$\tau$ (µs)", xlabel="Burst index")
        axs[2].xaxis.get_major_locator().set_params(integer=True)
        for a in axs:
            a.grid(True, alpha=0.4)
        axs[0].set_title(f"bursts > +{thr_db:g} dB over background, in-band "
                         f"{span_mhz:g} MHz around the LO" if not band_mhz
                         else f"bursts > +{thr_db:g} dB over background, "
                         f"in-band {band_mhz[0]:g}–{band_mhz[1]:g} MHz",
                         fontsize="medium",
                         pad=40 if rows and upright else 18)
        # legend outside: each run (scan parameters, number of events), then
        # its captures
        h, l = [], []
        for rid, lab, cap in groups:
            h.append(Line2D([], [], ls="none"))
            l.append(lab)
            for ev, n in cap:
                h.append(Line2D([], [], ls="none", marker="o", ms=7,
                                color=col[(rid, ev)]))
                l.append(f"ev {ev}: {n} burst{'s' * (n != 1)}")
        fig.legend(h, l, loc="outside right upper",
                   fontsize="x-small" if len(l) <= 45 else "xx-small",
                   handlelength=1.0, labelspacing=0.3,
                   ncol=int(np.ceil(len(l) / 45)))
    _print_burst_summary(rows, groups, thr_db, quiet_oob_db)
    if n_drop:
        print(f"  {n_drop} burst{'s' * (n_drop != 1)} dropped: in-band "
              f"spectrum not +{thr_db:g} dB over the reference")
    fig_q = None
    if quiet_oob_db is not None:
        qb = [r for r in rows if r["oob_db"] <= quiet_oob_db]
        if qb:
            with (contextlib.redirect_stdout(io.StringIO()) if quiet
                  else contextlib.nullcontext()):
                fig_q = plot_quiet_bursts(rows, max_db=quiet_oob_db,
                                          n_max=quiet_max,
                                          guard_mhz=guard_mhz, bin_ns=bin_ns,
                                          colors=col, big_font=big_font,
                                          lw=lw)
    return {"bursts": rows, "fig": fig, "fig_quiet": fig_q}


def plot_quiet_bursts(bursts, max_db=0.1, n_max=12, guard_mhz=2.0,
                      bin_ns=50.0, pad_us=5.0, colors=None, big_font=True,
                      lw=1.2):
    """the bursts of :func:`burst_summary` (its ``"bursts"``) that excite
    nothing out of band — out-of-band power at most ``max_db`` dB above the
    reference stretch's — at most ``n_max`` of them, strongest first.

    One row per burst. Left: the full captured spectrum (LO ± fs/2) of the
    burst window, the reference stretch's behind it (black dashed), the band
    shaded, and an inset on the band ± 2 ``guard_mhz``. Right: the in-band
    power in ``bin_ns`` bins, ``pad_us`` either side of the window (shaded),
    the background (black dashed) and the decay fit (black). ``colors``:
    ``{(rid, event): colour}``, as in the summary figure."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font
    B = sorted((r for r in bursts if r["oob_db"] <= max_db),
               key=lambda r: -r["amp_w"])
    if len(B) > n_max:
        print(f"[plot_quiet_bursts] {len(B)} bursts <= +{max_db:g} dB out of"
              f" band; showing the {n_max} strongest")
        B = B[:n_max]
    if not B:
        raise ValueError(f"no burst <= +{max_db:g} dB out of band")
    with plt.rc_context():
        if big_font:
            big_plt_font()
        fig, axs = plt.subplots(len(B), 2, squeeze=False,
                                figsize=(15, 3.6 * len(B) + 0.4),
                                width_ratios=[9, 6], constrained_layout=True)
        for k, (r, (a, b)) in enumerate(zip(B, axs)):
            col = (colors or {}).get((r["rid"], r["event"]), f"C{k % 10}")
            sp, band = r["spec"], np.array(r["band_hz"]) / 1e6
            f = sp["f"] / 1e6
            pd, pr = S.counts2_to_dbm(sp["p"]), S.counts2_to_dbm(sp["p_ref"])
            tag = (f"#{r['idx']} RID {r['rid']} ev {r['event']}, "
                   f"{r['t0']*1e3:.4f} ms")
            # full spectrum, reference behind
            for ax in (a, a.inset_axes([0.62, 0.5, 0.36, 0.46])):
                ax.plot(f, pr, color="k", ls=(0, (5, 2.5)), lw=lw, zorder=1.8,
                        label="reference stretch")
                ax.plot(f, pd, color=col, lw=lw * 0.7, zorder=2,
                        label=f"burst ({(r['t1'] - r['t0'])*1e6:.1f} µs)")
                ax.axvspan(*band, color="0.88", lw=0, zorder=0,
                           label="in-band")
                ax.grid(True, alpha=0.4)
            ins = ax
            z = (f >= band[0] - 2 * guard_mhz) & (f <= band[1] + 2 * guard_mhz)
            yz = np.r_[pd[z], pr[z]]
            ins.set(xlim=(band[0] - 2 * guard_mhz, band[1] + 2 * guard_mhz),
                    ylim=(yz.min() - 2, yz.max() + 2))
            ins.tick_params(labelsize="x-small")
            a.set(xlim=(f[0], f[-1]), ylabel="Power (dBm)",
                  title=f"{tag}: out of band {r['oob_db']:+.3f} dB "
                        f"(RBW {sp['rbw']/1e3:.0f} kHz, {sp['nseg']} seg.)")
            a.title.set_fontsize("small")
            a.legend(fontsize="x-small", loc="upper left")
            # in-band power vs time
            run = S._as_run(r["rid"])
            m = S._events(run, [r["event"]])[0]
            t0 = max(0.0, r["t0"] - pad_us * 1e-6)
            t1 = r["t1"] + pad_us * 1e-6
            tr = S.band_power_trace(run, m, r["band_hz"], lo=r["lo_hz"],
                                    sideband=r["sideband"],
                                    tlim=(t0 * 1e3, t1 * 1e3), time_unit="ms",
                                    n_points=max(10, int(round(
                                        (t1 - t0) / (bin_ns * 1e-9)))))
            x0 = r["t0"]
            b.plot((tr["t"] - x0) * 1e6, tr["p_w"] * 1e9, color=col, lw=lw,
                   zorder=2, label=f"in-band ({bin_ns:g} ns bins)")
            b.axhline(r["bg_w"] * 1e9, color="k", ls=(0, (5, 2.5)), lw=lw,
                      zorder=1.5, label="background")
            b.axvspan(0, (r["t1"] - x0) * 1e6, color=col, alpha=0.12, lw=0,
                      zorder=0, label="FFT window")
            d = r["decay"]
            if d is not None:
                b.plot((d["curve_t"] - x0) * 1e6, d["curve_p"] * 1e9,
                       color="k", lw=lw, zorder=3,
                       label=rf"exp. fit, $\tau$ = {d['tau']*1e6:.3g} µs")
            b.set(yscale="log", xlim=((t0 - x0) * 1e6, (t1 - x0) * 1e6),
                  ylim=(r["bg_w"] * 1e9 / 3, None),
                  ylabel="In-band power (nW)")
            b.legend(fontsize="x-small", loc="upper right")
            b.grid(True, alpha=0.4)
        axs[-1, 0].set_xlabel("Frequency (MHz)")
        axs[-1, 1].set_xlabel("Time from window start (µs)")
    return fig


def _band_traces(rid, band_mhz, events, lo_mhz, sideband, tlim, decimation,
                 show_drive=False):
    """in-band power traces as :func:`rfsoc_spectrum.analyze` makes them
    (:func:`rfsoc_spectrum.plot_band_filtered`, ``band_power=True``, the
    mean |v|² [code²] over ``decimation`` samples per point), drawn on a
    throwaway figure; returns its traces (t in ms)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    try:
        _, d = S.plot_band_filtered(
            rid, band_mhz, events=events, lo_mhz=lo_mhz, sideband=sideband,
            tlim=[tlim], time_unit="ms", decimation=decimation,
            envelope=False, power=True, split=False, ax=ax,
            show_drive=show_drive, return_data=True)
    finally:
        plt.close(fig)
    return d["traces"]


def hump_check(rids, events=None, tlim=(0, 100), band_mhz=(165.0, 185.0),
               noise=11567, lo_mhz=None, sideband=-1, decimation=3000,
               plot_us=100.0, smooth_ms=1.0, thr_db=0.3, min_ms=2.0,
               rbw_khz=100.0, zoom_rbw_khz=10.0,
               big_font=True, lw=1.2, quiet=False):
    """slow humps of the in-band power (ms-long plateaus a fraction of a dB
    up, not bursts) in every capture of ``rids``, and the full spectrum
    during them.

    ``rids``: an RID, a list of them, or ``(rid, [events])`` tuples to pick
    captures per run (``events`` applies to the plain RIDs). The in-band
    power is that of :func:`rfsoc_spectrum.analyze` with ``band_power=True``:
    the record band-filtered to ``band_mhz``, |v|² averaged over
    ``decimation`` samples per point [code²]; ``noise``: the background
    (no-electron noise) RID, its captures filtered the same way and averaged
    into one reference.
    The trace is smoothed over ``smooth_ms``; a
    hump is a stretch at least ``min_ms`` long where the smoothed power is
    ``thr_db`` dB or more above the capture's median. The full captured
    spectrum (LO ± fs/2, ``rbw_khz``) of the hump is compared with that of
    the rest of the capture in the SAME drive state (drive off if the hump
    has >= ``min_ms`` of drive-off time, else drive on), so the 350 MHz
    drive and its crosstalk do not enter the difference.

    One row per capture: in-band power vs time, averaged further to
    ``plot_us`` per point for display (the background run's the same way,
    black dashed; humps orange; the measured drive frequency on the right
    axis) | full spectrum of its largest hump (colour) on the reference
    (black dashed) | the hump's spectrum on the band at the finer
    ``zoom_rbw_khz``, with the background run's at the same RBW (black
    dashed). A capture without a hump shows only
    its time trace. Returns ``{"humps": [dicts: rid, event, t0, t1 (s),
    drive ("on"/"off"), d_in_db, d_out_db (hump - reference, in-band /
    out-of-band total), f_max (largest excess, Hz)], "fig"}``."""
    import contextlib
    import io
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter1d
    from edes.utils.plotting import big_plt_font
    items = [rids] if np.isscalar(rids) or isinstance(rids, tuple) \
        else list(rids)
    items = [it if isinstance(it, tuple) else (it, events) for it in items]
    band = (band_mhz[0] * 1e6, band_mhz[1] * 1e6)
    caps, humps = [], []
    mute = (contextlib.redirect_stdout(io.StringIO()) if quiet
            else contextlib.nullcontext())
    with mute:
        bgref = None
        if noise is not None:
            # every background capture through the same band, averaged
            bt = _band_traces(noise, band_mhz, None, lo_mhz, sideband, tlim,
                              decimation)
            t_b = bt[0]["t"]
            rows = np.vstack([b["mean"] if len(b["t"]) == len(t_b)
                              else np.interp(t_b, b["t"], b["mean"])
                              for b in bt])
            # the background spectrum, at the zoomed panel's RBW
            bsp = S.background_spectrum(noise, lo_mhz=lo_mhz,
                                        rbw_khz=zoom_rbw_khz,
                                        sideband=sideband)
            bgref = {"t": t_b * 1e-3, "y": np.nanmean(rows, 0),
                     "n": len(bt), "f": bsp["f"], "p": bsp["p"]}
        for rid, evs in items:
            run = S._as_run(rid)
            lo = S.lo_hz(run, lo_mhz)
            for tr in _band_traces(run, band_mhz, evs, lo_mhz, sideband, tlim,
                                   decimation):
                ev = tr["event"]
                m = next(x for x in S._events(run, [ev]))
                t, p = tr["t"] * 1e-3, tr["mean"]               # s, code²
                dt = float(np.median(np.diff(t)))
                med = float(np.nanmedian(p))
                ps = uniform_filter1d(p, max(1, int(round(
                    smooth_ms * 1e-3 / dt))), mode="nearest")
                hot = ps >= med * 10 ** (thr_db / 10)
                e = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0]))
                segs = [(t[a] - dt / 2, t[b - 1] + dt / 2)
                        for a, b in zip(e[::2], e[1::2])
                        if (b - a) * dt >= min_ms * 1e-3]
                # drive on: programmed and measured spans (_drive_on_ms)
                dw_ms = _drive_on_ms(run, m, lo_mhz, sideband)
                dw = [(u * 1e-3, v * 1e-3) for u, v in dw_ms]   # ms -> s
                cap = {"rid": rid, "event": ev, "t": t, "p": p, "ps": ps,
                       "med": med, "segs": segs, "drive": dw,
                       "drive_f": _drive_freq_ms(run, m, dw_ms, lo_mhz,
                                                 sideband),
                       "lo": lo, "spec": None}
                caps.append(cap)
                print(f"[hump_check] RID {rid} ev {ev}: {len(segs)} humps "
                      f">= +{thr_db:g} dB for >= {min_ms:g} ms")
                for h0, h1 in segs:
                    # split the hump and the rest of the capture by drive state
                    def cut(spans, on):
                        """``spans`` intersected with the drive on (or off)"""
                        out = []
                        for a, b in spans:
                            pts = [a, b] + [x for w in dw for x in w
                                            if a < x < b]
                            pts = sorted(pts)
                            for u, v in zip(pts[:-1], pts[1:]):
                                c = (u + v) / 2
                                if any(w0 <= c <= w1 for w0, w1 in dw) == on \
                                        and v - u > 50e-6:
                                    out.append((u, v))
                        return out
                    rest, a = [], t[0] - dt / 2
                    for u, v in segs:
                        if u > a:
                            rest.append((a, u))
                        a = v
                    rest.append((a, t[-1] + dt / 2))
                    hoff = cut([(h0, h1)], False)
                    on = sum(v - u for u, v in hoff) < min_ms * 1e-3
                    hw, rw = cut([(h0, h1)], on), cut(rest, on)
                    if not hw or not rw:
                        continue
                    kw = dict(lo=lo, rbw_hz=rbw_khz * 1e3, sideband=sideband,
                              quiet=True)
                    sh = S.spectrum(S.load_iq_windows(
                        run, m, tlim=[(u * 1e3, v * 1e3) for u, v in hw],
                        time_unit="ms")[0], S._capture_fs(run, m), **kw)
                    sr = S.spectrum(S.load_iq_windows(
                        run, m, tlim=[(u * 1e3, v * 1e3) for u, v in rw],
                        time_unit="ms")[0], S._capture_fs(run, m), **kw)
                    f = sh["f"]
                    inb = (f >= band[0]) & (f <= band[1])
                    d_in = 10 * np.log10(sh["p"][inb].sum() / sr["p"][inb].sum())
                    d_out = 10 * np.log10(sh["p"][~inb].sum()
                                          / sr["p"][~inb].sum())
                    dd = 10 * np.log10(uniform_filter1d(sh["p"], 9)
                                       / uniform_filter1d(sr["p"], 9))
                    h = {"rid": rid, "event": ev, "t0": h0, "t1": h1,
                         "drive": "on" if on else "off",
                         "t_used": sum(v - u for u, v in hw),
                         "d_in_db": float(d_in), "d_out_db": float(d_out),
                         "f_max": float(f[np.argmax(dd)])}
                    humps.append(h)
                    print(f"  hump {h0*1e3:.1f}-{h1*1e3:.1f} ms (drive "
                          f"{h['drive']}, {h['t_used']*1e3:.1f} ms used): "
                          f"in-band {d_in:+.2f} dB, out-of-band "
                          f"{d_out:+.2f} dB vs the rest; largest excess at "
                          f"{h['f_max']/1e6:.1f} MHz")
                    if cap["spec"] is None or (h1 - h0) > (
                            cap["spec"]["t1"] - cap["spec"]["t0"]):
                        cap["spec"] = {"f": f, "p": sh["p"], "p_ref": sr["p"],
                                       "dd": dd, "rbw": sh["rbw"], "hw": hw,
                                       **h}
                if cap["spec"] is not None:
                    # the band close-up at the finer RBW
                    hw = cap["spec"]["hw"]
                    sz = S.spectrum(S.load_iq_windows(
                        run, m, tlim=[(u * 1e3, v * 1e3) for u, v in hw],
                        time_unit="ms")[0], S._capture_fs(run, m), lo=lo,
                        rbw_hz=zoom_rbw_khz * 1e3, sideband=sideband,
                        quiet=True)
                    cap["spec"].update(f_z=sz["f"], p_z=sz["p"],
                                       rbw_z=sz["rbw"])
    if quiet:
        for h in humps:
            print(f"[hump_check] RID {h['rid']} ev {h['event']} "
                  f"{h['t0']*1e3:.1f}-{h['t1']*1e3:.1f} ms (drive "
                  f"{h['drive']}): in-band {h['d_in_db']:+.2f} dB, "
                  f"out-of-band {h['d_out_db']:+.2f} dB")
        if not humps:
            print("[hump_check] no humps found")
    if not caps:
        raise ValueError("no captures")
    bd = np.array(band) / 1e6
    with plt.rc_context():
        if big_font:
            big_plt_font()
        fig, axs = plt.subplots(len(caps), 3, squeeze=False,
                                figsize=(21, 3.8 * len(caps) + 0.5),
                                width_ratios=[7.5, 7, 5],
                                constrained_layout=True)
        for k, (c, (a, b, d)) in enumerate(zip(caps, axs)):
            col = f"C{k % 10}" if k % 10 != 7 else "C9"
            tag = f"RID {c['rid']} ev {c['event']}"
            # display points: plot_us averages of the decimated trace
            nb = max(1, int(round(plot_us * 1e-6 / float(
                np.median(np.diff(c["t"]))))))
            tm, pm = _rebin(c["t"], c["p"], nb)
            tm = tm * 1e3
            for j, (u, v) in enumerate(c["segs"]):
                a.axvspan(u * 1e3, v * 1e3, color="tab:orange", alpha=0.25,
                          lw=0, zorder=0.5, label="hump" if j == 0 else None)
            a.plot(tm, pm, color=col, lw=lw, zorder=2,
                   label=f"in-band ({plot_us:g} µs points)")
            ys = [pm]
            if bgref is not None:
                tb, yb = _rebin(bgref["t"], bgref["y"], nb)
                a.plot(tb * 1e3, yb, color="k", ls=(0, (5, 2.5)),
                       lw=lw * 1.3, zorder=1.6, label=f"background RID "
                       f"{noise} ({bgref['n']} capture"
                       f"{'s' * (bgref['n'] != 1)})")
                ys.append(yb)
            yv = np.concatenate(ys)
            y0, y1 = np.nanmin(yv), np.nanmax(yv)
            a.set(xlim=(tm[0], tm[-1]),
                  ylim=(y0 - 0.25 * (y1 - y0), y1 + (0.9 if k == 0 else 0.25)
                        * (y1 - y0)), xlabel="Time (ms)",
                  ylabel="In-band power (code²)", title=f"{tag}: in-band "
                  f"{bd[0]:g}–{bd[1]:g} MHz")
            h_, l_ = a.get_legend_handles_labels()
            df = c["drive_f"]
            if df is not None and np.isfinite(df["f_mhz"]).any():
                # the measured drive frequency, right axis
                ax_f = a.twinx()
                ax_f.grid(False)
                ax_f.plot(df["t"], df["f_mhz"], ".", ms=2.5,
                          color=S.DRIVE_F_COLOR, zorder=2.8,
                          label="drive frequency (right)")
                fk = df["f_mhz"][np.isfinite(df["f_mhz"])]
                pad = max(0.15 * (fk.max() - fk.min()), 0.005)
                ax_f.set_ylim(fk.min() - pad, fk.max() + pad)
                ax_f.ticklabel_format(axis="y", useOffset=False)
                ax_f.set_ylabel("Drive frequency (MHz)",
                                color=S.DRIVE_F_COLOR)
                ax_f.tick_params(axis="y", colors=S.DRIVE_F_COLOR)
                h2, l2 = ax_f.get_legend_handles_labels()
                h_, l_ = h_ + h2, l_ + l2
            if k == 0:                    # one legend, above the data
                a.legend(h_, l_, fontsize="small", loc="upper right",
                         ncol=2)
            a.grid(True, alpha=0.4)
            sp = c["spec"]
            if sp is None:
                for x in (b, d):
                    x.axis("off")
                b.text(0.5, 0.5, f"no hump >= +{thr_db:g} dB for "
                       f">= {min_ms:g} ms", ha="center", va="center",
                       transform=b.transAxes)
                continue
            f = sp["f"] / 1e6
            b.plot(f, S.counts2_to_dbm(sp["p_ref"]), color="k",
                   ls=(0, (5, 2.5)), lw=lw, zorder=1.8,
                   label=f"rest of capture, drive {sp['drive']}")
            b.plot(f, S.counts2_to_dbm(sp["p"]), color=col, lw=lw * 0.6,
                   zorder=2, label=f"hump {sp['t0']*1e3:.1f}–"
                   f"{sp['t1']*1e3:.1f} ms")
            b.axvspan(*bd, color="0.88", lw=0, zorder=0, label="in-band")
            b.set(xlim=(f[0], f[-1]), ylabel="Power (dBm)",
                  title=f"full spectrum (RBW {sp['rbw']/1e3:.0f} kHz)")
            b.legend(fontsize="small", loc="lower center")
            b.grid(True, alpha=0.4)
            # the hump's own spectrum on the band, no subtraction
            fz = sp["f_z"] / 1e6
            inb = (fz >= bd[0]) & (fz <= bd[1])
            ph = S.counts2_to_dbm(sp["p_z"])
            d.plot(fz[inb], ph[inb], color=col, lw=lw * 0.6, zorder=2,
                   label="hump")
            yv = ph[inb]
            if bgref is not None:
                pb = S.counts2_to_dbm(np.interp(sp["f_z"][inb], bgref["f"],
                                                bgref["p"]))
                d.plot(fz[inb], pb, color="k", ls=(0, (5, 2.5)), lw=lw * 1.3,
                       zorder=1.6, label=f"background RID {noise}")
                yv = np.r_[yv, pb]
            # headroom above the data for the legend, so it covers no curve
            d.legend(fontsize="small", loc="upper center", ncol=2)
            yv = yv[np.isfinite(yv)]
            d.set(xlim=tuple(bd), ylim=(yv.min() - 1, yv.max()
                                        + 0.25 * (yv.max() - yv.min())),
                  ylabel="Power (dBm)",
                  title=f"hump, RBW {sp['rbw_z']/1e3:.0f} kHz: in-band "
                        f"{sp['d_in_db']:+.2f} dB")
            d.xaxis.set_major_locator(plt.MultipleLocator(5))
            d.grid(True, alpha=0.4)
        for x in axs[-1, 1:]:
            if x.axison:
                x.set_xlabel("Frequency (MHz)")
    return {"humps": humps, "fig": fig}


def _drive_on_ms(run, m, lo_mhz=None, sideband=-1):
    """drive-on spans of one capture [ms]: the programmed ones
    (:func:`rfsoc_spectrum.windows_from_pulse`) merged with the measured
    ones (:func:`rfsoc_spectrum.drive_windows`). Measured alone misses the
    end of a chirp whose crosstalk fades with frequency (RID 11806: on 2-60
    ms, measured only to 44 ms, past ~373 MHz); programmed alone misses a
    re-armed sequence (RID 11166)."""
    spans = []
    try:
        spans += S.windows_from_pulse(run, phase="on", time_unit="ms", m=m)
    except (ValueError, KeyError):
        pass
    try:
        spans += S.drive_windows(run, m, phase="on", time_unit="ms",
                                 thresh=0.25, lo=lo_mhz, sideband=sideband,
                                 quiet=True)
    except (ValueError, KeyError, FileNotFoundError):
        pass
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def _drive_freq_ms(run, m, spans, lo_mhz=None, sideband=-1):
    """the measured drive frequency inside ``spans`` [ms]
    (:func:`rfsoc_spectrum.drive_frequency`), None if there is none"""
    if not spans:
        return None
    from scipy.ndimage import median_filter
    try:
        df = S.drive_frequency(run, m, lo=lo_mhz, sideband=sideband,
                               spans=spans, time_unit="ms")
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"[drive] RID {run.get('rid', '?')}: no drive frequency — {e}")
        return None
    # where the crosstalk is weak the search can lock onto another line:
    # drop the frames more than 2 MHz off the running median of the found ones
    k = np.flatnonzero(np.isfinite(df["f_mhz"]))
    if k.size > 5:
        ref = median_filter(df["f_mhz"][k], size=301, mode="nearest")
        bad = k[np.abs(df["f_mhz"][k] - ref) > 2.0]
        df["f_mhz"] = df["f_mhz"].copy()
        df["f_mhz"][bad] = np.nan
    return df


def _hump_frames(rid, event, noise, tlim, n_fr, rbw_khz, navg, band_mhz,
                 lo_mhz, sideband, decimation, n_restarts, model_kw, big_font,
                 lw, step_us=None):
    """the figure of :func:`hump_animation` and a ``draw(i)`` that puts
    frame ``i`` (of ``n_fr``) on it; returns ``(fig, draw, n_fr)``. With
    ``n_fr=None`` the frames start every ``step_us`` µs instead (default:
    one Welch window, i.e. back to back with no overlap), as many as fit in
    ``tlim``."""
    import os
    import matplotlib.pyplot as plt
    from scipy.fft import next_fast_len
    import edes.modules.detection.detection_utils as U
    from edes.utils.plotting import big_plt_font
    if noise is None:
        raise ValueError("give the background RID as noise=<rid>")
    model_kw = dict(model_kw or {})
    run = S._as_run(rid)
    m = S._events(run, [event])[0]
    lo = S.lo_hz(run, lo_mhz)
    fs = S._capture_fs(run, m)
    band = (band_mhz[0] * 1e6, band_mhz[1] * 1e6)
    # the segment S.spectrum picks for this RBW, and navg of them at 50 %
    nseg = int(next_fast_len(int(np.ceil(S._ENBW["hann"] * fs
                                         / (rbw_khz * 1e3)))))
    nwin = nseg * (navg + 1) // 2
    with np.load(os.path.join(run["rfsoc"]["fetch_dir"], m["npz"])) as d:
        iq = d["iq"]
    i0 = max(0, int(tlim[0] * 1e-3 * fs))
    i1 = min(iq.shape[0], int(tlim[1] * 1e-3 * fs)) - nwin
    if n_fr is None:
        step = nwin if step_us is None else max(1, int(round(
            step_us * 1e-6 * fs)))
        starts = np.arange(i0, i1 + 1, step)
        n_fr = starts.size
    else:
        starts = np.linspace(i0, i1, n_fr).astype(int)
    t_c = (starts + nwin / 2) / fs * 1e3                     # ms
    kw = dict(lo=lo, rbw_hz=rbw_khz * 1e3, sideband=sideband, quiet=True)

    def frame(i):
        """the Welch spectrum [dBm] of frame ``i``"""
        a = starts[i]
        z = np.empty(nwin, dtype=np.complex64)
        z.real, z.imag = iq[a:a + nwin, 0], iq[a:a + nwin, 1]
        sx = S.spectrum(z, fs, **kw)
        return sx, S.counts2_to_dbm(sx["p"])
    sx0, p0 = frame(0)
    f, rbw = sx0["f"], sx0["rbw"]
    fm = f / 1e6
    inb = (f >= band[0]) & (f <= band[1])
    # y limits from every 20th frame
    smp = np.array([frame(i)[1] for i in range(0, n_fr, max(1, n_fr // 50))])
    # background at the same RBW, and its fit on the band
    bsp = S.background_spectrum(noise, lo_mhz=lo_mhz, rbw_khz=rbw_khz,
                                sideband=sideband)
    center, span = (band[0] + band[1]) / 2, band[1] - band[0]
    _, _, _, nf, b_rbw = _fit_background(
        noise, lo_mhz, rbw_khz, sideband, center, span, 2.0, n_restarts,
        model_kw, bspec=bsp)
    ff = np.linspace(*band, 2000)
    bfit = U.hot_electron_noise_dbm(ff, *nf["popt"], rbw=b_rbw, **model_kw)
    pb = S.counts2_to_dbm(np.interp(f, bsp["f"], bsp["p"]))
    # the in-band power, decimation samples per point (as S.analyze)
    n_pts = max(10, int(round((tlim[1] - tlim[0]) * 1e-3 * fs / decimation)))
    tr = S.band_power_trace(run, m, band, lo=lo, sideband=sideband,
                            tlim=tlim, time_unit="ms", n_points=n_pts)
    dw = _drive_on_ms(run, m, lo_mhz, sideband)
    dfr = _drive_freq_ms(run, m, dw, lo_mhz, sideband)

    def f_drive(tc):
        """the measured drive frequency at ``tc`` ms, NaN if it is off"""
        if dfr is None or not any(u <= tc <= v for u, v in dw):
            return np.nan
        k = np.flatnonzero(np.isfinite(dfr["f_mhz"]))
        if not k.size:
            return np.nan
        return float(dfr["f_mhz"][k[np.argmin(np.abs(dfr["t"][k] - tc))]])
    T = nwin / fs * 1e3                                      # ms
    with plt.rc_context():
        if big_font:
            big_plt_font()
        fig = plt.figure(figsize=(16, 9), constrained_layout=True)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 2], width_ratios=[3, 2])
        at = fig.add_subplot(gs[0, :])
        af, ab = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        for j, (u, v) in enumerate(dw):
            at.axvspan(u, v, color="tab:green", alpha=0.15, lw=0, zorder=0,
                       label="drive on" if j == 0 else None)
        at.plot(tr["t"] * 1e3, tr["p_w"] * 1e9, color="C0", lw=lw * 0.6,
                marker="." if n_pts <= 500 else None, ms=4,
                label=f"in-band {band_mhz[0]:g}–{band_mhz[1]:g} MHz "
                      f"({decimation} samples/pt)")
        cur = at.axvspan(t_c[0] - T / 2, t_c[0] + T / 2, color="tab:red",
                         alpha=0.5, lw=0, zorder=3, label="this window")
        at.set(xlim=tlim, xlabel="Time (ms)", ylabel="In-band power (nW)",
               title=f"RID {rid} ev {event}: {navg} FFTs of "
                     f"{nseg / fs * 1e6:.0f} µs averaged per frame "
                     f"({T * 1e3:.0f} µs window, RBW {rbw / 1e3:.0f} kHz)")
        at.legend(fontsize="small", loc="upper right")
        lines = []
        for a, k in ((af, slice(None)), (ab, inb)):
            a.plot(fm[k], pb[k], color="k", ls=(0, (5, 2.5)), lw=lw * 1.3,
                   zorder=1.6, label=f"background RID {noise} ({bsp['n']} "
                                     f"capture{'s' * (bsp['n'] != 1)})")
            ln, = a.plot(fm[k], p0[k], color="C0", lw=lw * 0.8, zorder=2,
                         label="window")
            lines.append((ln, k))
            a.set(xlabel="Frequency (MHz)", ylabel="Power (dBm)")
            a.grid(True, alpha=0.4)
        dl = af.axvline(fm[0], color="tab:red", ls="--", lw=lw, zorder=3,
                        label=r"$f_\mathrm{drive}$ (when on)")
        dh = ab.axvline(band_mhz[0], color="tab:purple", ls="--", lw=lw * 1.3,
                        zorder=3, label=r"$f_\mathrm{drive}/2$ (when on)")
        ab.plot(ff / 1e6, bfit, color="k", lw=lw * 1.4, zorder=1.7,
                label="background fit")
        af.set(xlim=(fm[0], fm[-1]),
               ylim=(np.nanpercentile(smp, 0.5) - 3, np.nanmax(smp) + 0.3
                     * (np.nanmax(smp) - np.nanpercentile(smp, 0.5))),
               title="full span")
        af.axvspan(*band_mhz, color="0.88", lw=0, zorder=0)
        sb = np.r_[smp[:, inb].ravel(), bfit]
        # headroom above the data for the legends, so they cover no curve
        y0, y1 = np.nanmin(sb) - 2, np.nanmax(sb)
        ab.set(xlim=band_mhz, ylim=(y0, y1 + 0.45 * (y1 - y0)),
               title="in-band")
        af.legend(fontsize="small", loc="upper right")
        ab.legend(fontsize="small", loc="upper center", ncol=2)
        txt = af.text(0.01, 0.02, "", transform=af.transAxes, va="bottom",
                      fontsize="small",
                      bbox=dict(fc="white", ec="0.8", alpha=0.85))

    def draw(i):
        """frame ``i`` on the figure"""
        pi = p0 if i == 0 else frame(i)[1]
        for ln, k in lines:
            ln.set_ydata(pi[k])
        fd = f_drive(t_c[i])
        on = bool(np.isfinite(fd))
        dl.set_visible(on)
        dh.set_visible(on)
        if on:
            dl.set_xdata([fd, fd])
            dh.set_xdata([fd / 2, fd / 2])
        cur.set_x(t_c[i] - T / 2)
        txt.set_text(f"frame {i + 1}/{n_fr}, t = {t_c[i]:.3f} ms"
                     + (f", drive on at {fd:.2f} MHz (half {fd / 2:.2f})"
                        if on else ", drive off"))
    return fig, draw, n_fr


def hump_animation(rid, event=1, noise=11567, tlim=(0, 100), duration_s=30.0,
                   fps=30, rbw_khz=100.0, navg=10, band_mhz=(165.0, 185.0),
                   lo_mhz=None, sideband=-1, decimation=3000, n_restarts=60,
                   model_kw=None, out=None, dpi=60, big_font=True, lw=1.2):
    """an animated GIF of one capture's spectrum vs time, ``duration_s`` at
    ``fps`` frames per second, stepping through ``tlim`` (ms).

    Each frame is a Welch spectrum: ``navg`` Hann-windowed FFT segments
    (50 % overlap), each as long as the RBW ``rbw_khz`` needs (ENBW / RBW),
    averaged — the window is (``navg`` + 1) / 2 segments long and centred
    on the frame's time; frames are spread evenly over ``tlim`` (and overlap
    when they are closer than one window). Top: the in-band power
    (``band_mhz``) vs time, the drive-on spans green (:func:`_drive_on_ms`),
    the current window shaded red. Bottom: the window's spectrum over the
    whole captured span (LO ± fs/2) and on the band, with the background
    (``noise``: its captures averaged, same RBW) black dashed and, on the
    band, its circuit-model fit (:func:`_fit_background`) black. While the
    drive is on, its measured frequency is a red dashed line on the full
    span and half of it a purple dashed line on the band. ``out``: the .gif
    to write (default ``hump_<rid>_ev<event>.gif`` in the current
    directory); ``dpi`` sets its size (60: 960 x 540 px). Returns the
    path."""
    import os
    import matplotlib.pyplot as plt
    n_fr = int(round(duration_s * fps))
    fig, draw, _ = _hump_frames(rid, event, noise, tlim, n_fr, rbw_khz,
                                navg, band_mhz, lo_mhz, sideband, decimation,
                                n_restarts, model_kw, big_font, lw)
    out = os.path.expanduser(out or f"hump_{rid}_ev{event}.gif")
    fig.set_dpi(dpi)
    fig.canvas.draw()
    fig.set_layout_engine("none")          # freeze the layout: faster frames
    _write_gif(fig, draw, n_fr, out, 1000 / fps)
    plt.close(fig)
    return out


def _write_gif(fig, draw, n_fr, out, frame_ms):
    """every frame of ``draw`` (``n_fr`` of them) into the GIF ``out``,
    ``frame_ms`` each"""
    import os
    from PIL import Image
    gif = []                               # paletted frames: ~0.5 MB each,
    for i in range(n_fr):                  # not 2 MB of RGBA
        draw(i)
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                              fig.canvas.buffer_rgba())
        gif.append(im.convert("RGB").quantize(
            64, method=Image.Quantize.FASTOCTREE))
    gif[0].save(out, save_all=True, append_images=gif[1:],
                duration=int(round(frame_ms)), loop=0)
    print(f"[gif] {n_fr} frames, {frame_ms:g} ms each "
          f"({n_fr * frame_ms / 1e3:.1f} s) -> {out} "
          f"({os.path.getsize(out) / 1e6:.1f} MB)")


def animation_step(rid, event=1, noise=11567, tlim=(0, 100),
                   fft_window_step=None, rbw_khz=100.0, navg=10,
                   band_mhz=(165.0, 185.0),
                   lo_mhz=None, sideband=-1, decimation=3000, n_restarts=60,
                   model_kw=None, dpi=80, interval_ms=200, savefig=False,
                   out=None, big_font=True, lw=1.2):
    """:func:`hump_animation` as a frame stepper in the notebook: play /
    pause, a frame slider and ◀ ▶ buttons (ipywidgets; the arrow keys step
    the slider once it has focus). Same frames and panels as the GIF —
    each frame's window is fixed by the RBW (``navg`` segments of the
    length ``rbw_khz`` needs, at 50 %) and slides over ``tlim`` (ms) by
    ``fft_window_step`` µs per frame; the default (None) steps one whole
    window, so the frames tile ``tlim`` back to back with no overlap (a
    shorter step overlaps them, a longer one skips data) — each drawn when
    it is shown,
    so nothing big is stored in the notebook; ``interval_ms`` between frames
    when playing. Top panel: the in-band power, ``decimation`` samples per
    point. ``savefig=True`` also writes every frame to the GIF ``out``
    (default ``hump_<rid>_ev<event>.gif``), ``interval_ms`` per frame. Needs
    a live kernel. Returns the widget (display it, or leave it last in the
    cell)."""
    import io
    import matplotlib.pyplot as plt
    import ipywidgets as W
    fig, draw, n_frames = _hump_frames(
        rid, event, noise, tlim, None, rbw_khz, navg, band_mhz, lo_mhz,
        sideband, decimation, n_restarts, model_kw, big_font, lw,
        step_us=fft_window_step)
    print(f"[animation_step] {n_frames} frames over {tlim[0]:g}–{tlim[1]:g} ms")
    fig.set_dpi(dpi)
    fig.canvas.draw()
    fig.set_layout_engine("none")          # freeze the layout: faster frames
    plt.close(fig)                         # not shown by the inline backend
    if savefig:
        import os
        _write_gif(fig, draw, n_frames, os.path.expanduser(
            out or f"hump_{rid}_ev{event}.gif"), interval_ms)
    img = W.Image(format="png")

    def show(i):
        draw(i)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        img.value = buf.getvalue()
    play = W.Play(value=0, min=0, max=n_frames - 1, step=1,
                  interval=interval_ms, description="play")
    slider = W.IntSlider(value=0, min=0, max=n_frames - 1, step=1,
                         description="frame", continuous_update=False,
                         layout=W.Layout(width="60%"))
    W.jslink((play, "value"), (slider, "value"))
    prev = W.Button(description="◀", layout=W.Layout(width="45px"))
    nxt = W.Button(description="▶", layout=W.Layout(width="45px"))
    prev.on_click(lambda _: setattr(slider, "value", max(0, slider.value - 1)))
    nxt.on_click(lambda _: setattr(slider, "value",
                                   min(n_frames - 1, slider.value + 1)))
    slider.observe(lambda ch: show(ch["new"]), names="value")
    show(0)
    return W.VBox([W.HBox([play, prev, nxt, slider]), img])
