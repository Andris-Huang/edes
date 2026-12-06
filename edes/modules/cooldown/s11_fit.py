"""Complex S11 fit of a reflection resonator (one port), robust to cable delay and over/under-coupling.

Model:  S11(f) = A exp(i(phi0 - 2 pi f tau)) [1 - (2 Ql / |Qc|) exp(i theta) / (1 + 2 i Ql (f/fr - 1))]
  Ql = loaded Q, |Qc| e^{-i theta} = complex coupling Q (theta = impedance mismatch / asymmetry)
  1/Qc_eff = Re(e^{i theta} / |Qc|) = cos(theta)/|Qc|,   1/Qi = 1/Ql - 1/Qc_eff        (Khalil et al. 2012)
On resonance (theta = 0): S11 = 1 - 2 Ql/Qc  -> under-coupled (Qc > Qi): > 0, over-coupled: < 0 (circle around 0).

Initial guesses come from the data (dip frequency, -3 dB width of the |S11|^2 dip, depth, phase slope off
resonance); then scipy least_squares on real+imag. Returns a dict with values and 1-sigma errors.
"""
import numpy as np
from scipy.optimize import least_squares


def model(p, f):
    A, phi0, tau, fr, Ql, Qc, th = p
    return A * np.exp(1j * (phi0 - 2 * np.pi * (f - fr) * tau)) * \
        (1 - (2 * Ql / Qc) * np.exp(1j * th) / (1 + 2j * Ql * (f / fr - 1)))


def guess(f, z):
    mag2 = np.abs(z) ** 2
    i0 = np.argmin(mag2)
    fr = f[i0]
    n = max(len(f) // 10, 3)
    base = np.median(np.r_[mag2[:n], mag2[-n:]])
    half = (base + mag2[i0]) / 2                      # half depth of the |S11|^2 dip -> FWHM = fr / Ql
    lo = np.where(mag2[:i0] > half)[0]; hi = np.where(mag2[i0:] > half)[0]
    fl = f[lo[-1]] if len(lo) else f[0]; fh = f[i0 + hi[0]] if len(hi) else f[-1]
    Ql = fr / max(fh - fl, f[1] - f[0])
    # cable delay: phase slope far from resonance (beyond 4 linewidths), after removing the resonance term
    ph = np.unwrap(np.angle(z))
    far = np.abs(f - fr) > 4 * fr / Ql
    tau = -np.polyfit(f[far], ph[far], 1)[0] / (2 * np.pi) if far.sum() > 10 else 0.0
    A = np.sqrt(base)
    # over- vs under-coupled: does the circle (delay removed) wind around the origin?
    zc = z * np.exp(2j * np.pi * f * tau)
    wind = np.abs(np.sum(np.diff(np.unwrap(np.angle(zc)))))
    d = np.sqrt(mag2[i0] / base)                     # |1 - 2Ql/Qc|
    r = (1 + d) if wind > np.pi else (1 - d)         # 2 Ql/Qc
    Qc = 2 * Ql / max(r, 1e-3)
    phi0 = np.angle(z[0] * np.exp(2j * np.pi * (f[0] - fr) * tau))
    return [A, phi0, tau, fr, Ql, Qc, 0.0]


def fit_s11(f, z, window=None):
    """f [Hz], z complex S11. window: fit only |f - f_dip| < window/2 (Hz); default = whole trace."""
    f = np.asarray(f, float); z = np.asarray(z, complex)
    if window is not None:
        m = np.abs(f - f[np.argmin(np.abs(z))]) < window / 2
        f, z = f[m], z[m]
    p0 = guess(f, z)
    # refine phi0 with the other guesses fixed (cheap 1-D scan)
    best = min(np.linspace(-np.pi, np.pi, 73),
               key=lambda a: np.sum(np.abs(model([p0[0], a] + p0[2:], f) - z) ** 2))
    p0[1] = best

    def res(p):
        d = model(p, f) - z
        return np.r_[d.real, d.imag]
    lb = [0, -np.inf, -1e-6, f.min(), 1, 1, -np.pi / 2]
    ub = [np.inf, np.inf, 1e-6, f.max(), 1e8, 1e9, np.pi / 2]
    p0 = np.clip(p0, np.array(lb) + 1e-12, np.array(ub) - 1e-12)
    r = least_squares(res, p0, bounds=(lb, ub), x_scale='jac', max_nfev=20000)
    p = r.x
    J = r.jac; dof = max(len(r.fun) - len(p), 1)
    s2 = np.sum(r.fun ** 2) / dof
    try:
        sc = np.where(np.abs(p) > 0, np.abs(p), 1.0)
        sc[2] = max(abs(p[2]), 1e-9); sc[3] = (f.max() - f.min())            # tau, fr: physical scales
        Js = J * sc[None, :]
        cov = np.linalg.inv(Js.T @ Js) * s2 * np.outer(sc, sc)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        cov = np.full((len(p), len(p)), np.nan); err = np.full(len(p), np.nan)
    A, phi0, tau, fr, Ql, Qc, th = p
    Qce = Qc / np.cos(th)
    Qi = 1 / (1 / Ql - 1 / Qce)
    # error propagation for Qi, Qc_eff (numerical gradient on Ql, Qc, th)
    def derived(q):
        qce = q[5] / np.cos(q[6]); return np.array([qce, 1 / (1 / q[4] - 1 / qce)])
    g = np.zeros((2, len(p)))
    for k in (4, 5, 6):
        h = np.zeros(len(p)); h[k] = 1e-6 * max(abs(p[k]), 1e-3)
        g[:, k] = (derived(p + h) - derived(p - h)) / (2 * h[k])
    derr = np.sqrt(np.clip(np.diag(g @ cov @ g.T), 0, None))
    rel_rms = np.sqrt(np.mean(np.abs(model(p, f) - z) ** 2)) / A
    return dict(fr=fr, fr_err=err[3], Ql=Ql, Ql_err=err[4], Qc=Qce, Qc_err=derr[0], Qi=Qi, Qi_err=derr[1],
                Qc_abs=Qc, theta=th, A=A, phi0=phi0, tau=tau, rel_rms=rel_rms, success=bool(r.success),
                n_points=len(f), p=p)
