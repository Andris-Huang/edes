"""Case study 2026-11-17: RID 12405 (persist-trigger scan point #1, Ex 0, tip 695 V) -
in-band signal vs tip-off TTL and the 349 MHz parametric drive bursts.

    python -m edes.experiments.analysis.cases.rid12405_drive_11172026 [--events 1 2 4 5 8]
                                                   [--rid 12405] [--out DIR] [--tmax 40]

Writes to ``/home/electron/data/rid12405_ev1_drive_11172026/`` (never into the repo):

* ``rid<RID>_ev<n>_signal_vs_drive.png``: in-band power 170-180 MHz (20 us bins), drive
  crosstalk 348.7-349.3 MHz, spectrogram (200 us frames) with f_drive/2 of every burst;
  trigger (= tip-off TTL + start of the drive sequence) red dashed, persistence start dotted
* ``summary_<events>.json``: per event and burst: in-band power during the burst / in the gap
  after it, drive crosstalk level, peak frequency of the in-band excess
* printed: band powers vs time (tank / off-tank / far bands: is the excess tank-filtered?),
  power steps at the burst edges against steps at random times, and the drive line level per
  burst vs its programmed gain

Findings (event 1; the other usable events 2, 4, 5, 8 are tip-on noise that drops at the tip-off):
* the excess starts at 8.85-8.9 ms (persistence window from 9.0 ms, trigger 9.998 ms), i.e. it
  is what triggered the capture, ~3 ms before the first burst (12.0 ms); peak 10-13 ms, back to
  baseline ~22 ms, it does NOT stop at the tip-off
* broadband: x4-5 in the tank band but x7-13 at 171-173 / 176-178 MHz, +30-50 % at 150-160 /
  190-200 MHz
* steps at burst edges (+3 sigma at 12 ms, -4 sigma at 22 ms) are within the steps at random
  times of the same decaying excess (up to 5 sigma): no significant drive correlation
* drive line in the ADC: exactly the programmed frequencies, but -87.6 dBm at gain x0.3 falling
  to -89.0 dBm at x0.7 in every frequency block (expected +7.4 dB); the board code sets the
  register to int(gain * 32766), so the anomaly is after the register (DAC path / crosstalk path)
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

from edes.utils.plotting import big_plt_font, plot_ax                  # noqa: E402
import edes.experiments.analysis.sa_rfsoc_corr as C                    # noqa: E402
import edes.experiments.analysis.rfsoc_spectrum as S                   # noqa: E402

OUT_DEFAULT = "/home/electron/data/rid12405_ev1_drive_11172026"
STEP_US = 20.0          # power trace resolution
FRAME_US = 200.0        # spectrogram frame (5 kHz bins)
SG_BAND = (172.5, 176.5)  # MHz, spectrogram span
IN_BAND = (170.0, 180.0)
DRIVE_BAND = (348.7, 349.3)
BANDS = {"tank 174-175.2": (174.0, 175.2), "off 171-173": (171.0, 173.0),
         "off 176-178": (176.0, 178.0), "far 150-160": (150.0, 160.0),
         "far 190-200": (190.0, 200.0)}


def bursts(cfg, t_trig_ms):
    """[(t_on, t_off, f_drive MHz, gain scale)] of the programmed sequence, capture ms"""
    offs = cfg.get("pulse_repeat_freq_offsets_mhz") or [0.0]
    gains = cfg.get("pulse_repeat_gain_scales") or [1.0]
    on = cfg["pulse_on_us"] / 1e3
    per = on + cfg["pulse_off_us"] / 1e3
    t0 = t_trig_ms + cfg["pulse_initial_delay_us"] / 1e3
    return [(t0 + k * per, t0 + k * per + on, cfg["pulse_freq"] + offs[k % len(offs)],
             gains[k % len(gains)]) for k in range(cfg["pulse_repeats"])]


def band_power_nw(z, fs, lo, band_mhz, nb):
    """(t ms, mean power nW per nb samples) in an RF band (lower sideband)"""
    y = S.band_filter(z.copy(), fs, (band_mhz[0] * 1e6, band_mhz[1] * 1e6), lo=lo, sideband=-1)
    p = np.abs(y) ** 2
    del y
    n = p.size // nb * nb
    t = (np.arange(n // nb) + 0.5) * nb / fs * 1e3
    return t, S.counts2_to_w(p[:n].reshape(-1, nb).mean(1)) * 1e9


def spectrogram(z, fs, lo, band_mhz, frame_us):
    nf = int(round(frame_us * 1e-6 * fs))
    nfr = z.size // nf
    win = np.hanning(nf).astype(np.float32)
    fr = np.fft.fftshift(np.fft.fftfreq(nf, 1 / fs))
    f_rf = (lo - fr) / 1e6                                   # lower sideband: RF = LO - f_bb
    sel = (f_rf >= band_mhz[0]) & (f_rf <= band_mhz[1])
    sg = np.empty((nfr, sel.sum()), np.float32)
    for i in range(nfr):
        sg[i] = np.abs(np.fft.fftshift(np.fft.fft(z[i * nf:(i + 1) * nf] * win))[sel]) ** 2
    f = f_rf[sel]
    o = np.argsort(f)
    t = (np.arange(nfr) + 0.5) * nf / fs * 1e3
    return t, f[o], 10 * np.log10(sg[:, o] + 1e-9) + float(S.counts2_to_dbm(1.0))


def edge_steps(t, p, edges, controls, w=0.4, guard=0.02):
    """(after - before) / its standard error, mean over w ms on each side of each time"""
    def one(e):
        b = p[(t > e - w) & (t < e - guard)]
        a = p[(t > e + guard) & (t < e + w)]
        return float((a.mean() - b.mean()) / np.sqrt(a.var() / a.size + b.var() / b.size)), \
            float(a.mean() / b.mean())
    return {float(e): one(e) for e in edges}, [one(e)[0] for e in controls]


def drive_line_levels(run, m, cfg, lo, t_trig_ms):
    """dBm of the drive line (peak within 50 kHz of each burst's frequency, 1.8 ms Hann FFT)"""
    B = bursts(cfg, t_trig_ms)
    z, fs, _ = S.load_iq(run, m, tlim=(0, min(B[-1][1] + 1, 1e9)), time_unit="ms")
    dbm0 = float(S.counts2_to_dbm(1.0))
    out = []
    for k, (a, b, f, g) in enumerate(B):
        i0, n = int((a + 0.1) * 1e-3 * fs), int((b - a - 0.2) * 1e-3 * fs)
        if i0 + n > z.size:
            break
        win = np.hanning(n)
        F = np.fft.fft(z[i0:i0 + n] * win)
        frf = (lo - np.fft.fftfreq(n, 1 / fs)) / 1e6
        s = np.abs(frf - f) < 0.05
        j = np.argmax(np.abs(F[s]))
        out.append({"k": k + 1, "f_drive": round(f, 3), "gain": g, "f_peak": round(float(frf[s][j]), 4),
                    "dBm": round(float(10 * np.log10(np.abs(F[s][j]) ** 2 / win.sum() ** 2) + dbm0), 2)})
    return out


def analyse_event(run, ev, out, t_max):
    cfg = run["rfsoc"]["rfsoc_status"]["config"]
    lo = S.lo_hz(run)
    m = C._select_events(run, [ev])[0]
    t_trig = C.trigger_time_s(run, m) * 1e3
    ring = m.get("ring") or {}
    t_ps = ring["i_persist_start"] / (ring["fs_mhz"] * 1e3) if "i_persist_start" in ring else None
    z, fs, _ = S.load_iq(run, m, tlim=(0, t_max), time_unit="ms")
    nb = int(round(STEP_US * 1e-6 * fs))

    p_t, p_w = band_power_nw(z, fs, lo, IN_BAND, nb)
    _, pd = band_power_nw(z, fs, lo, DRIVE_BAND, nb)
    pd_db = 10 * np.log10(np.maximum(pd, 1e-15))
    pd_db -= np.median(pd_db[p_t < t_trig])
    t_sg, f_sg, sg = spectrogram(z, fs, lo, SG_BAND, FRAME_US)
    pk = np.argmax(sg, 1)
    snr = sg[np.arange(len(pk)), pk] - np.median(sg, 1)
    f_line = np.where(snr > 10, f_sg[pk], np.nan)

    # band powers (0.5 ms bins) and steps at the burst edges (50 us bins)
    nb2 = int(round(500e-6 * fs))
    bands = {k: band_power_nw(z, fs, lo, v, nb2) for k, v in BANDS.items()}
    t50, p50 = band_power_nw(z, fs, lo, IN_BAND, int(round(50e-6 * fs)))
    del z

    B = bursts(cfg, t_trig)
    pre_end = (t_ps if t_ps is not None else t_trig) - 0.5
    base = float(np.median(p_w[p_t > t_max - 10]))
    pre = p_w[p_t < pre_end]
    edges = [t_trig] + [x for a, b, _, _ in B for x in (a, b) if b < t_max - 0.5]
    ctrl = [e for e in np.arange(t_trig + 0.5, min(t_max, B[3][1]) - 0.5, 0.5)
            if min(abs(e - x) for x in edges) > 0.3]
    steps, ctl = edge_steps(t50, p50, edges, ctrl)
    rows = []
    for k, (a, b, f, g) in enumerate(B):
        if b > t_max:
            break
        in_b = (t_sg >= a) & (t_sg < b)
        fl = np.nanmedian(f_line[in_b]) if np.any(np.isfinite(f_line[in_b])) else np.nan
        off = p_w[(p_t >= b) & (p_t < b + 2)]
        rows.append({"k": k + 1, "t": [round(a, 3), round(b, 3)], "f_drive": round(f, 3),
                     "half": round(f / 2, 4), "gain": g,
                     "P_on": round(float(p_w[(p_t >= a) & (p_t < b)].mean()), 3),
                     "P_gap_after": round(float(off.mean()), 3) if off.size else None,
                     "drive_dB": round(float(pd_db[(p_t >= a + 0.1) & (p_t < b - 0.1)].mean()), 1),
                     "f_line": None if np.isnan(fl) else round(float(fl), 4)})
    don = pd_db > 10
    above = p_w > base + 3 * np.std(pre)
    pk_i = int(np.argmax(np.convolve(p_w, np.ones(25) / 25, "same")))
    res = {"t_trig": round(t_trig, 4), "t_persist_start": None if t_ps is None else round(t_ps, 4),
           "drive_on_edges_measured": [round(float(x), 3) for x in
                                       p_t[1:][np.diff(don.astype(int)) == 1][:3]],
           "baseline_nW": round(base, 3), "pre_mean_nW": round(float(pre.mean()), 3),
           "peak_t": round(float(p_t[pk_i]), 3),
           "last_above_3sd": round(float(p_t[np.flatnonzero(above)[-1]]), 3) if above.any() else None,
           "edge_steps_sigma": {f"{e:.3f}": [round(s, 2), round(r, 3)] for e, (s, r) in steps.items()},
           "random_steps_sigma_rms": round(float(np.std(ctl)), 2) if ctl else None,
           "random_steps_sigma_max": round(float(np.max(np.abs(ctl))), 2) if ctl else None,
           "band_power_nW": {k: {"t": [round(float(x), 2) for x in v[0]],
                                 "p": [round(float(x), 4) for x in v[1]]} for k, v in bands.items()},
           "bursts": rows}

    fig, ax = plt.subplots(3, 1, figsize=(15, 12), sharex=True, layout="constrained")
    for a in ax:
        for (u, v, f, g) in B:
            if u < t_max:
                a.axvspan(u, v, color="C2", alpha=0.12, lw=0)
        a.axvline(t_trig, color="C3", ls="--", lw=1.5)
        if t_ps is not None:
            a.axvline(t_ps, color="0.3", ls=":", lw=1.5)
    plot_ax(ax[0], p_t, p_w, color="C0", lw=1)
    ax[0].axhline(base, color="k", ls="--", lw=1)
    ax[0].set_ylabel("in-band P [nW]\n%g-%g MHz" % IN_BAND)
    ax[0].set_title(f"RID {run['rid']} event {ev}: trigger = tip-off TTL + drive sequence start "
                    f"{t_trig:.3f} ms (red dashed); persistence from "
                    f"{t_ps if t_ps is not None else float('nan'):.2f} ms (dotted); bursts green")
    plot_ax(ax[1], p_t, pd_db, color="C1", lw=1)
    for (u, v, f, g) in B:
        if u < t_max:
            ax[1].text((u + v) / 2, 1.02, f"{f:.2f}\n×{g}", transform=ax[1].get_xaxis_transform(),
                       ha="center", va="bottom", fontsize=9)
    ax[1].set_ylabel("drive %g-%g MHz\n[dB re pre-trigger]" % DRIVE_BAND)
    im = ax[2].pcolormesh(t_sg, f_sg, sg.T, shading="auto", cmap="viridis",
                          vmin=np.percentile(sg, 50), vmax=np.percentile(sg, 99.9))
    for (u, v, f, g) in B:
        if u < t_max:
            ax[2].plot([u, v], [f / 2, f / 2], color="w", lw=2)
    ax[2].set_ylabel("RF [MHz]")
    ax[2].set_xlabel("time in capture [ms]")
    ax[2].set_xlim(0, t_max)
    fig.colorbar(im, ax=ax[2], label=f"dBm per {1e3 / FRAME_US:.0f} kHz bin", pad=0.01)
    ax[2].set_title(f"spectrogram, {FRAME_US:g} us frames; white bars = f_drive/2 of each burst")
    fn = os.path.join(out, f"rid{run['rid']}_ev{ev}_signal_vs_drive.png")
    fig.savefig(fn, dpi=110)
    plt.close(fig)
    print("saved", fn)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rid", type=int, default=12405)
    ap.add_argument("--events", type=int, nargs="+", default=[1])
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--tmax", type=float, default=40.0, help="ms analysed in detail")
    ap.add_argument("--no-drive-levels", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    big_plt_font()
    run = C.load_run(a.rid)
    cfg = run["rfsoc"]["rfsoc_status"]["config"]
    lo = S.lo_hz(run)
    summary = {}
    for ev in a.events:
        s = analyse_event(run, ev, a.out, a.tmax)
        if not a.no_drive_levels:
            m = C._select_events(run, [ev])[0]
            s["drive_line"] = drive_line_levels(run, m, cfg, lo, s["t_trig"])
        summary[ev] = s
        print(f"\n== event {ev}: trigger {s['t_trig']} ms, persist start {s['t_persist_start']} ms, "
              f"measured drive edges {s['drive_on_edges_measured']}, baseline {s['baseline_nW']} nW, "
              f"peak {s['peak_t']} ms, last >3sd {s['last_above_3sd']} ms")
        print("   steps at edges [sigma, ratio]:", s["edge_steps_sigma"],
              f"| random times rms {s['random_steps_sigma_rms']}, max {s['random_steps_sigma_max']}")
        for r in s["bursts"]:
            print("  ", r)
        for r in s.get("drive_line", []):
            print(f"   drive burst {r['k']:2d}  {r['f_drive']:.2f} MHz  x{r['gain']}  {r['dBm']:.1f} dBm")
    fn = os.path.join(a.out, "summary_%s.json" % "_".join(map(str, a.events)))
    json.dump(summary, open(fn, "w"), indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
