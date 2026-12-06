#!/usr/bin/env python3
"""
evaporation_model.py
====================
A time-linked fit of the windowed RFSoC spectra: instead of fitting the
electron number n and temperature Te of every window independently (where only
their product is measured), both follow ONE pair of rate equations across the
capture — evaporation over the trap barrier, then slow cooling — and the
spectra of all windows are fitted together.

Picture
-------
Right after loading the cloud is hot. Electrons whose energy reaches the
barrier U escape (evaporation): n falls fast and, because every escaping
electron carries away more than the average energy, the ones left behind cool.
Once Te is well below U the evaporation rate exp(-U/Te) has collapsed and the
remaining cloud loses its energy slowly — internal energy converted into the
detected (axial) motion and dissipated in the tank resistor — with a time
constant tau_c.

With energies in kelvin (k_B = 1)::

    dn/dt = -nu * n * exp(-U / Te)                     evaporation
    dE/dt = (U + kappa*Te) * dn/dt                     energy carried off
            - c * n * (Te - Tr) / tau_c                cooling towards Tr
    E     = c * n * Te                                 c = heat capacity / k_B

``kappa`` is the energy an escaping electron carries above the barrier, in
units of Te (~1), and ``c`` the heat capacity per electron of the reservoir
(1 for the detected axis alone). Fitted: n0, Te0 (at the power maximum), nu,
tau_c and U; each window keeps its own fz and Qe. Each window's model spectrum
is averaged (in linear power) over ``n_sub`` instants inside the window, since
n and Te change within a 0.5 ms window early on.

The fit is profiled: for every trial (n0, Te0, nu, tau_c, U) each window's
(fz, Qe) is refitted, warm-started, and the outer least squares sees the
concatenated residuals of all windows.

Usage::

    import edes.experiments.analysis.evaporation_model as EV
    ev = EV.fit_evaporation_model(11526, noise=11567, events=[1], tlim=(0, 30))
    ev["params"], ev["errors"], ev["t"], ev["n"], ev["Te"]
"""
from __future__ import annotations

import numpy as np

import edes.experiments.analysis.rfsoc_spectrum as S
import edes.experiments.analysis.sa_rfsoc_corr as C

PARAMS = ("n0", "Te0", "nu", "tau_c", "U")


def evolve(t, n0, Te0, nu, tau_c, U, t0=0.0, Tr=10.0, kappa=1.0, c=1.0):
    """n(t), Te(t) from the rate equations, starting at t0 [s]."""
    from scipy.integrate import solve_ivp
    t = np.atleast_1d(np.asarray(t, float))

    def rhs(_, y):
        n, E = max(y[0], 1e-30), max(y[1], 1e-30)
        Te = E / (c * n)
        dn = -nu * n * np.exp(-U / Te)
        dE = (U + kappa * Te) * dn - c * n * (Te - Tr) / tau_c
        return [dn, dE]

    t1 = max(float(t.max()), t0 + 1e-9)
    sol = solve_ivp(rhs, (t0, t1), [n0, c * n0 * Te0], method="LSODA",
                    t_eval=np.clip(np.sort(t), t0, t1), rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    order = np.argsort(np.argsort(t))
    n = sol.y[0][order]
    Te = sol.y[1][order] / (c * n)
    return n, Te


def _window_model_dbm(f, n_sub, Te_sub, fz, Qe, noise_params, rbw, model_kw):
    """a window's model spectrum: linear-power mean over its sub-instants"""
    import edes.modules.detection.detection_utils as U
    p = 0.0
    for n, Te in zip(n_sub, Te_sub):
        p = p + 10 ** (U.hot_electron_signal_dbm(
            f, n, Te, fz, Qe, *noise_params, rbw=rbw, **model_kw) / 10)
    return 10 * np.log10(p / len(n_sub))


def fit_evaporation_model(rid, noise=None, noise_params=None, events=(1,),
                          tlim=None, t_window=0.5, n_windows=30,
                          time_unit="ms", rbw_khz=50.0, span_mhz=20.0,
                          Tr=10.0, kappa=1.0, c=1.0, n_sub=3,
                          U_K=None, U_bounds=(300.0, 3e4),
                          Te_bounds=(10.0, 3e4), n_bounds=(1e3, 1e9),
                          nu_bounds=(1e1, 1e7), tau_bounds=(1e-4, 1.0),
                          starts=None, compare_free=True, plot=True,
                          model_kw=None, quiet=False, **fit_kw):
    """Joint fit of all windows of ONE capture with the evaporation +
    cooling model (module docstring).

    The windows, spectra, background and in-band power come from
    :func:`rfsoc_spectrum.fit_circuit_model` (``fit_kw`` goes there; it runs
    once, with Te held at 3000 K, only to set things up and to seed fz, Qe).

    ``U_K``: hold the barrier at this value [K]; None (default) fits it within
    ``U_bounds``. ``Te_bounds`` bounds the initial temperature Te0: the
    loading energy (a few eV at most) sets the top, ~3e4 K, not the axial
    trap depth — the cloud may start above the barrier, which is exactly
    what evaporation removes. ``starts``: a list of initial guesses
    ``{"n0", "Te0", "nu", "tau_c", "U"}``; the best fit wins (default: three,
    with U = 1000, 3000, 1e4 K).

    ``compare_free``: also fit every window on its own with n and Te both
    free (the best any per-window model can do) for the comparison.

    Returns ``{"params", "errors", "chi2", "dof", "chi2_free", "t" [s, fine
    grid], "n", "Te", "windows": {"t_start", "t_mid", "n", "Te", "fz_MHz",
    "Qe", "rms", "rms_fixedTe", "rms_free"}, "fig", "base"}``, ``base`` being
    the fit_circuit_model output."""
    from scipy.optimize import least_squares
    import edes.modules.detection.detection_utils as U
    model_kw = dict(model_kw or {})
    model_kw.setdefault("Tr", Tr)
    fit_kw.setdefault("start_at_max", True)
    base = S.fit_circuit_model(rid, noise=noise, noise_params=noise_params,
                               events=list(events), tlim=tlim,
                               t_window=t_window, n_windows=n_windows,
                               time_unit=time_unit, rbw_khz=rbw_khz,
                               span_mhz=span_mhz, fix="Te",
                               Te_upperbound=3000, ne_upperbound=1e8,
                               plot=False, quiet=True, model_kw=model_kw,
                               **fit_kw)
    cap = base["captures"][0]
    npar = np.asarray(base["noise"]["popt"], float)
    use_w = cap["has_signal"] & ~cap["no_line"] & np.isfinite(cap["n"])
    idx = np.flatnonzero(use_w)
    f, msk, rbw = cap["f"], cap["fit_mask"], cap["rbw"]
    fm = f[msk]
    Pw = cap["P_dbm"][idx][:, msk]
    tw = cap["t_window"]
    t_start = cap["t_start"][idx]
    t0 = float(t_start[0])
    sub = (np.arange(n_sub) + 0.5) / n_sub * tw
    t_sub = (t_start[:, None] + sub[None, :])          # nw × n_sub
    nw = len(idx)
    span_lo, span_hi = fm.min() / 1e6, fm.max() / 1e6
    if not quiet:
        print(f"[evap] {cap['label']}: {nw} windows from {t0*1e3:.3g} ms, "
              f"{len(fm)} bins each, {n_sub} sub-instants per window")

    # per-window (fz, log10 Qe), warm-started from the Te = 3000 K fits
    inner = np.column_stack([cap["fz_MHz"][idx], np.log10(cap["Qe"][idx])])
    inner_lo = np.array([span_lo, 0.0])
    inner_hi = np.array([span_hi, 3.0])

    def unpack(x):
        d = dict(zip(PARAMS, 10 ** np.asarray(x, float)))
        if U_K is not None:
            d["U"] = float(U_K)
        return d

    def inner_fit(i, nn, TT):
        def res(y):
            return (_window_model_dbm(fm, nn, TT, y[0], 10 ** y[1], npar,
                                      rbw, model_kw) - Pw[i])
        r = least_squares(res, np.clip(inner[i], inner_lo, inner_hi),
                          bounds=(inner_lo, inner_hi), x_scale=[0.3, 0.05],
                          max_nfev=60, method="trf")
        inner[i] = r.x
        return r.fun

    def resid(x):
        p = unpack(x)
        try:
            nn, TT = evolve(t_sub.ravel(), p["n0"], p["Te0"], p["nu"],
                            p["tau_c"], p["U"], t0=t0, Tr=Tr, kappa=kappa,
                            c=c)
        except RuntimeError:
            return np.full(nw * len(fm), 1e3)
        nn, TT = nn.reshape(nw, n_sub), TT.reshape(nw, n_sub)
        if not (np.all(np.isfinite(nn)) and np.all(TT > 0)):
            return np.full(nw * len(fm), 1e3)
        return np.concatenate([inner_fit(i, nn[i], TT[i]) for i in range(nw)])

    lo = np.log10([n_bounds[0], Te_bounds[0], nu_bounds[0], tau_bounds[0],
                   U_bounds[0]])
    hi = np.log10([n_bounds[1], Te_bounds[1], nu_bounds[1], tau_bounds[1],
                   U_bounds[1]])
    free = np.ones(5, bool)
    if U_K is not None:
        free[4] = False

    # starting points: n0*Te0 from the first window (n at Te = 3000 K)
    nT0 = cap["n"][idx[0]] * 3000.0
    if starts is None:
        starts = []
        for Ust in ((1e3, 3e3, 1e4) if U_K is None else (U_K,)):
            Te0 = max(1.5 * Ust, 5e3)
            starts.append({"n0": nT0 / Te0, "Te0": Te0, "nu": 1e3 / np.exp(-Ust / Te0),
                           "tau_c": 1e-2, "U": Ust})
    best = None
    inner0 = inner.copy()
    for k, st in enumerate(starts):
        inner[:] = inner0
        x0 = np.clip(np.log10([st[p] for p in PARAMS]), lo + 1e-6, hi - 1e-6)

        def rfree(xf, x0=x0):
            x = x0.copy()
            x[free] = xf
            return resid(x)

        r = least_squares(rfree, x0[free], bounds=(lo[free], hi[free]),
                          diff_step=3e-3, x_scale=0.3, max_nfev=400,
                          method="trf")
        x = x0.copy()
        x[free] = r.x
        ssr = float(np.sum(r.fun ** 2))
        if not quiet:
            p = unpack(x)
            print(f"[evap] start {k + 1}/{len(starts)} (U0 = {st['U']:g} K): "
                  f"rms {np.sqrt(ssr / r.fun.size):.3f} dB   "
                  + "  ".join(f"{q} {p[q]:.3g}" for q in PARAMS), flush=True)
        if best is None or ssr < best[1]:
            best = (x, ssr, r, inner.copy())
    x, ssr, r, inner_best = best
    inner[:] = inner_best
    resid(x)                                   # leave inner at the optimum
    fun = resid(x)
    p = unpack(x)

    # errors from the profiled Jacobian, in log10 -> linear
    J = r.jac
    dof = fun.size - (free.sum() + 2 * nw)
    s2 = float(np.sum(fun ** 2)) / max(1, dof)
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        elog = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        elog = np.full(free.sum(), np.nan)
    errs = dict.fromkeys(PARAMS, 0.0)
    for q, e in zip(np.array(PARAMS)[free], elog):
        errs[q] = p[q] * np.log(10) * e

    # per-window summaries and comparisons
    t_mid = t_start + tw / 2
    n_mid, Te_mid = evolve(t_mid, p["n0"], p["Te0"], p["nu"], p["tau_c"],
                           p["U"], t0=t0, Tr=Tr, kappa=kappa, c=c)
    rms_w = np.sqrt(np.mean(fun.reshape(nw, -1) ** 2, 1))
    rms_free = np.full(nw, np.nan)
    if compare_free:
        for i in range(nw):
            rf = U.fit_signal_spectrum(
                fm, Pw[i], npar, rbw, p0=[cap["n"][idx[i]], 3000,
                                          inner[i, 0], 10 ** inner[i, 1]],
                lo=[1, 1, span_lo, 1], hi=[1e10, 1e7, span_hi, 1000],
                n_restarts=60, **model_kw)
            rms_free[i] = rf["rms"]
    # chi² on the same footing as te_profile: noise from the best per-window
    # fits, N_eff = bins / ENBW
    enbw = S._ENBW.get("hann", 1.5)
    sig2 = np.nanmin(np.vstack([rms_w, rms_free]), 0) ** 2
    chi2 = float(np.sum(np.mean(fun.reshape(nw, -1) ** 2, 1) / sig2)
                 * len(fm) / enbw)
    chi2_free = (float(np.sum(rms_free ** 2 / sig2) * len(fm) / enbw)
                 if compare_free else np.nan)
    tf = np.linspace(t0, t_start[-1] + tw, 400)
    nf, Tf = evolve(tf, p["n0"], p["Te0"], p["nu"], p["tau_c"], p["U"],
                    t0=t0, Tr=Tr, kappa=kappa, c=c)
    out = {"params": p, "errors": errs, "chi2": chi2,
           "dof": int(dof), "chi2_free": chi2_free,
           "n_params": int(free.sum() + 2 * nw),
           "n_params_free": 4 * nw,
           "t": tf, "n": nf, "Te": Tf, "t0": t0,
           "windows": {"t_start": t_start, "t_mid": t_mid, "n": n_mid,
                       "Te": Te_mid, "fz_MHz": inner[:, 0],
                       "Qe": 10 ** inner[:, 1], "rms": rms_w,
                       "rms_fixedTe": cap["rms"][idx], "rms_free": rms_free},
           "settings": {"Tr": Tr, "kappa": kappa, "c": c, "n_sub": n_sub,
                        "U_fixed": U_K},
           "fig": None, "base": base,
           "_fit": {"fm": fm, "Pw": Pw, "t_sub": t_sub, "npar": npar,
                    "rbw": rbw, "model_kw": model_kw, "idx": idx}}
    if not quiet:
        print(f"[evap] best: " + "  ".join(
            f"{q} = {p[q]:.3g} ± {errs[q]:.2g}" for q in PARAMS))
        print(f"[evap] rms per window: model {np.mean(rms_w):.3f} dB, "
              f"Te=3000K per-window {np.nanmean(cap['rms'][idx]):.3f} dB"
              + (f", free per-window {np.nanmean(rms_free):.3f} dB"
                 if compare_free else ""))
        if compare_free:
            print(f"[evap] chi² {chi2:.0f} with {out['n_params']} params vs "
                  f"{chi2_free:.0f} with {out['n_params_free']} (free n, Te "
                  f"per window)")
    if plot:
        out["fig"] = plot_evaporation_fit(out, time_unit=time_unit)
    return out


def plot_evaporation_fit(ev, time_unit="ms", n_show=3, lw=1.2,
                         big_font=True):
    """2×2: spectra with the joint model; n(t) and Te(t); per-window fit
    quality against the per-window fits; fz and Qe."""
    import matplotlib.pyplot as plt
    s_to = 1e6 * C._unit_scale("us", time_unit)
    w, d, p = ev["windows"], ev["_fit"], ev["params"]
    base_cap = ev["base"]["captures"][0]
    bg = ev["base"]["noise"]
    with C._rc(big_font=big_font):
        fig, ax = plt.subplots(2, 2, constrained_layout=True, figsize=(15, 9))
        a = ax[0, 0]
        if "p_dbm" in bg:
            a.plot(bg["f"] / 1e6, bg["p_dbm"], color="k", ls=(0, (5, 2.5)),
                   lw=lw * 1.6, zorder=1.8, label="background")
        nw = len(w["t_start"])
        pick = np.unique(np.linspace(0, nw - 1, min(n_show, nw)).astype(int))
        for k, i in enumerate(pick):
            col = f"C{k}"
            a.plot(d["fm"] / 1e6, d["Pw"][i], color=col, lw=lw * 0.7,
                   alpha=0.5)
            nn, TT = evolve(d["t_sub"][i], p["n0"], p["Te0"], p["nu"],
                            p["tau_c"], p["U"], t0=ev["t0"],
                            **{k2: ev["settings"][k2]
                               for k2 in ("Tr", "kappa", "c")})
            a.plot(d["fm"] / 1e6,
                   _window_model_dbm(d["fm"], nn, TT, w["fz_MHz"][i],
                                     w["Qe"][i], d["npar"], d["rbw"],
                                     d["model_kw"]),
                   color=col, lw=lw * 1.8,
                   label=f"t = {w['t_start'][i]*s_to:.3g} {time_unit}")
        a.set(xlabel="Frequency (MHz)", ylabel="Power spectrum (dBm)",
              title=f"{base_cap['label']} — evaporation + cooling model")
        a.legend(fontsize="small")

        a = ax[0, 1]
        t = ev["t"] * s_to
        a.plot(t, ev["n"], color="C0", lw=lw * 1.8, label="$n$")
        a.set(yscale="log", xlabel=f"Time ({time_unit})",
              ylabel="Electron number $n$")
        a2 = a.twinx()
        a2.plot(t, ev["Te"], color="tab:red", lw=lw * 1.8, label="$T_e$")
        a2.axhline(p["U"], color="tab:red", ls=":", lw=lw,
                   label=f"barrier $U$ = {p['U']:.3g} K")
        a2.set(yscale="log", ylabel="$T_e$ (K)")
        a2.grid(False)
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        e = ev["errors"]
        a.legend(h1 + h2, l1 + l2, fontsize="small", loc="upper right",
                 title=(rf"$\nu$ = {p['nu']:.3g} s$^{{-1}}$, "
                        rf"$\tau_c$ = {p['tau_c']*s_to:.3g} ± "
                        rf"{e['tau_c']*s_to:.2g} {time_unit}"),
                 title_fontsize="small")

        a = ax[1, 0]
        tm = w["t_start"] * s_to
        a.plot(tm, w["rms"], "o-", color="C0", lw=lw, ms=5,
               label=f"joint model ({ev['n_params']} params)")
        a.plot(tm, w["rms_fixedTe"], "s--", color="C1", lw=lw, ms=4,
               label="per window, $T_e$ = 3000 K")
        if np.isfinite(w["rms_free"]).any():
            a.plot(tm, w["rms_free"], "^:", color="C2", lw=lw, ms=5,
                   label=f"per window, $n$ & $T_e$ free "
                         f"({ev['n_params_free']} params)")
        a.set(xlabel=f"FFT window start ({time_unit})",
              ylabel="Fit residual rms (dB)", title="fit quality per window")
        a.legend(fontsize="small")

        a = ax[1, 1]
        a.plot(tm, w["Qe"], "o--", color="C0", lw=lw, ms=5, label="$Q_e$")
        a.set(xlabel=f"FFT window start ({time_unit})",
              ylabel="Electron quality factor $Q_e$")
        a2 = a.twinx()
        a2.plot(tm, w["fz_MHz"], "o--", color="tab:red", lw=lw, ms=5,
                label="$f_z$")
        a2.set_ylabel("$f_z$ (MHz)")
        a2.grid(False)
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, fontsize="small")
        for a in ax.flat:
            a.grid(True, alpha=0.4)
    return fig
