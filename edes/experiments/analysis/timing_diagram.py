"""
timing_diagram.py  -  the programmed timing of one trapping / background run (RID), read back from what the run
stored, on one time axis relative to the trigger (persist confirmation):

  (1) detection: the trigger condition (``rfsoc_persist_us`` before the trigger) and the DDR4 record span
  (2) tip: the APPLIED ON / OFF level [V] (h5 ``tip_hv_V_on`` / ``tip_hv_V_off`` = Rigol CH1 / CH3) switched by the
      tip-off TTL (``switch_delay_us`` / ``switch_on_us`` / repeats). Background runs (``is_background``) never reach
      the trap-run ON level: CH1 sits at the trap-run OFF level (FET_V_nominal - V_off_change) and CH3 30 V below, so
      the TTL only moves the tip 550 -> 520 V (dashed grey: the TTL a trap run would apply)
  (3) trap RF: power after the ZX73 VA relative to V_hold (linear, in-situ calibration), from the stored AWG
      waveform (``awg_wave_t_s`` / ``awg_wave_V``) started by the first TTL edge; flat for runs without an AWG
  (4) parametric (tickle) drive: the programmed bursts (``drive_bursts``), DAC amplitude

Left column: the whole record; right column: a zoom (``zoom_ms``, default the first 12 ms after the trigger, from
-2 ms). Also returns the run's timing/config summary (``config_summary``).

    import edes.experiments.analysis.timing_diagram as TD
    out = TD.timing_diagram(12656, save="/home/electron/data/trapping_ldo_11202026")   # -> timing_rid12656.png
"""
import os

import numpy as np

import edes.experiments.analysis.sa_rfsoc_corr as C
import edes.experiments.analysis.rfsoc_spectrum as S

ARTIQ_PY = "/home/electron/miniconda3/envs/artiq/bin/python"
TIP_COLOR, RF_COLOR, DRIVE_COLOR, DET_COLOR, REC_COLOR = "C0", "C1", "C2", "C3", "0.6"


def live_run(rid):
    """a run dict for a RID that is STILL RUNNING (no .h5 yet): its arguments from the ARTIQ schedule
    (master_schedule) and the board session's config.json (standby_out/artiq_<rid>_*, over ssh)."""
    import json
    import subprocess
    # the schedule over the master's RPC, with the ARTIQ env's python (sipyco is not in env e)
    py = ("from sipyco.pc_rpc import Client; import json; c = Client('::1', 3251, 'master_schedule'); "
          "s = c.get_status(); c.close_rpc(); print(json.dumps({str(k): v for k, v in s.items()}, default=str))")
    r = subprocess.run([ARTIQ_PY, "-c", py], capture_output=True, text=True, timeout=30)
    st = json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else {}
    ent = st.get(str(int(rid)))
    if ent is None:
        raise FileNotFoundError("RID %d: no .h5 and not in the ARTIQ schedule" % rid)
    args = dict(ent["expid"].get("arguments") or {})
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "xilinx@rfsoc",
                          "cat /home/xilinx/jupyter_notebooks/Feedback-drive/standby_out/artiq_%d_*/config.json"
                          % int(rid)], capture_output=True, text=True, timeout=30)
    cfg = json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else {}
    return {"rid": int(rid), "h5": "000%06d-%s.h5" % (int(rid), ent["expid"].get("class_name", "")),
            "args": args, "live": True, "board_config_found": bool(cfg), "sa_reps": [],
            "rfsoc": {"rfsoc_status": {"config": cfg}, "rfsoc_pulse_spec": None, "manifest": []}}


TIP_BG_MARGIN_V = C.TIP_BG_MARGIN_V
tip_levels = C.tip_levels      # (applied_on, applied_off, trap_on, trap_off, source); shared with ft_v2


def _tip_note(cfg):
    if cfg["tip_on_V"] is None:
        return None
    if cfg["background"]:
        return ("BACKGROUND: tip never at the trap ON level (%s V); held at the trap OFF level %s V, the TTL only "
                "steps it to %s V (no emission expected)" % (cfg["tip_trap_on_V"], cfg["tip_on_V"],
                                                                     cfg["tip_off_V"]))
    return "trap run: tip %s V (emitting) until the TTL, then %s V" % (cfg["tip_on_V"], cfg["tip_off_V"])


def _hold_ms(aw, level_db, arg_s):
    """hold time (ms) at ``level_db`` (dB rel. P_load): the argument if stored, else measured on the stored
    AWG waveform (defaults are not written into the expid)"""
    if arg_s is not None:
        return float(arg_s) * 1e3
    if aw is None or level_db is None:
        return None
    t, rel = np.asarray(aw["t_s"], float), 10 * np.log10(np.maximum(np.asarray(aw["rel_p"], float), 1e-12))
    i = np.where(np.abs(rel - float(level_db)) < 0.05)[0]
    if i.size < 2:
        return None
    blocks = np.split(i, np.where(np.diff(i) > 1)[0] + 1)      # contiguous holds (a ramp may cross the level)
    b = max(blocks, key=lambda x: t[x[-1]] - t[x[0]])
    return round(float(t[b[-1]] - t[b[0]]) * 1e3, 1)


def config_summary(rid):
    """dict of the run's timing-relevant settings (as programmed / stored)."""
    run = S._as_run(rid) if not isinstance(rid, dict) else rid
    a = run.get("args") or {}
    c = S._drive_fields(run)
    ms = C._select_events(run)
    m = ms[0] if ms else None
    t_trig = C.trigger_time_s(run, m)
    n = (m or {}).get("n_samples")
    fs = 552.96e6
    rec = (-t_trig * 1e3, ((n / fs) - t_trig) * 1e3) if n else None
    bc = (run["rfsoc"].get("rfsoc_status") or {}).get("config") or {}
    if rec is None and bc.get("window_us"):
        rec = (-t_trig * 1e3, float(bc["window_us"]) / 1e3)
    aw = S.awg_wave(run)
    t_on, t_off, trap_on, trap_off, t_src = tip_levels(run)
    cfg = {
        "rid": int(run["rid"]), "class": os.path.basename(run.get("h5", "")).split("-", 1)[-1].replace(".h5", ""),
        "background": bool(a.get("is_background")),
        "dc": {k: a.get(k) for k in ("Ex", "Ey", "Ez", "U1", "U2", "U3", "U4", "U5") if a.get(k) is not None},
        "ring_V": a.get("FET_V_fixed"),
        # APPLIED tip levels (Rigol CH1 before / CH3 during the tip-off TTL); background: never the trap ON level
        "tip_on_V": t_on, "tip_off_V": t_off, "tip_source": t_src,
        # the levels a trap run with these arguments applies (FET_V_nominal, FET_V_nominal - V_off_change)
        "tip_trap_on_V": trap_on, "tip_trap_off_V": trap_off,
        "valon_dBm": a.get("P_load"), "persist_us": a.get("rfsoc_persist_us"),
        "record_ms": rec, "trigger_in_record_ms": t_trig * 1e3,
        "tip_off_mode": a.get("tip_off_mode"),
        "switch": dict({k: c.get(k) for k in ("switch_delay_us", "switch_on_us", "switch_off_us", "switch_repeats")},
                       # 2026-11-28: held TTL (forced-window flow): HIGH from the edge to the next arm (past the window)
                       hold=bool(c.get("switch_hold_after_event")), window_us=c.get("window_us")),
        "drive": {"freq_MHz": c.get("pulse_freq"), "amp": c.get("pulse_voltage"),
                  "delay_us": c.get("pulse_initial_delay_us"),
                  "on_us": c.get("pulse_on_us") or c.get("pulse_length_us"), "off_us": c.get("pulse_off_us"),
                  "repeats": c.get("pulse_repeats"), "file": os.path.basename(str(a.get("rfsoc_pulse_config") or ""))},
        "awg": None if aw is None else {"V_hold": aw["V_hold"], "V_dip": aw["V_dip"], "dip_dB": round(aw["dip_db"], 2),
                                        "profile": aw["profile"], "t_delay_ms": a.get("t_delay", 0) * 1e3,
                                        "t_down_ms": (a.get("t_down") or 0) * 1e3,
                                        "t_dwell_ms": (a.get("t_dwell") or 0) * 1e3,
                                        "t_up_ms": (a.get("t_up") or 0) * 1e3},
        # forced-window sequence (FeedbackWithRFSoCForcedWindow, 2026-11-25): RF profile in dB rel. P_load
        "forced": None if a.get("P_detect_db") is None else {
            "rf_delay_ms": float(a.get("t_rf_delay") or 0) * 1e3, "P_low_db": a.get("P_low_db"),
            "P_detect_db": a.get("P_detect_db"), "t_low_ms": _hold_ms(aw, a.get("P_low_db"), a.get("t_low")),
            "t_detect_ms": _hold_ms(aw, a.get("P_detect_db"), a.get("t_detect")), "ramp": a.get("profile_ramp"),
            "va_cal": os.path.basename(str(a.get("va_calibration") or "")),
            "at_load_end": a.get("force_at_load_end"), "profile_json": a.get("profile_json") or ""},
        # parametric drive in the event window (board param_drive, 2026-11-28); pd_dac absent = the 11-28 runs that
        # drove DAC 1, which is NOT connected (the tickle chain is on DAC 0): no drive reached the trap
        "pd": None if not c.get("param_drive") else {
            "gain": float(c.get("pd_gain") or 0), "freq_MHz": (float(c["pd_freq_mhz"]) if float(c.get("pd_freq_mhz") or -1) > 0
                                                               else 2 * float(c.get("read_freq") or 0)),
            "dac": c.get("pd_dac"), "nat_delay_ms": float(c.get("pd_nat_delay_us") or 0) / 1e3,
            "forced_delay_ms": float(c.get("pd_forced_delay_us") or 2000) / 1e3,
            "stop_ms": float(c.get("pd_stop_us") if (c.get("pd_stop_us") or -1) > 0 else (c.get("window_us") or 0)) / 1e3},
        "reps": a.get("N_repetition"),
        "bg_captures": a.get("rfsoc_bg_captures") if a.get("is_background") else None,
    }
    cfg["tip_note"] = _tip_note(cfg)
    return cfg


def _tip_trace(cfg, t0, t1):
    """(t, V) of the tip in ms rel. trigger: ``tip_on_V`` before the first TTL edge, ``tip_off_V`` while the TTL is
    HIGH (background runs: 550 -> 520 V, the applied levels)."""
    sw = cfg["switch"]
    von, voff = cfg["tip_on_V"] or 1.0, cfg["tip_off_V"] if cfg["tip_off_V"] is not None else 0.0
    d = float(sw.get("switch_delay_us") or 0) / 1e3
    on = float(sw.get("switch_on_us") or 0) / 1e3
    off = float(sw.get("switch_off_us") or 0) / 1e3
    reps = max(1, int(sw.get("switch_repeats") or 1))
    if sw.get("hold"):                     # held until the next arm: off for the rest of the shown time
        return np.array([t0, d, d, max(t1, d)]), np.array([von, von, voff, voff])
    t, v = [t0], [von]
    for k in range(reps):
        a = d + k * (on + off)
        t += [a, a, a + on, a + on]
        v += [von, voff, voff, von]
    t.append(max(t1, t[-1]))
    v.append(von)
    return np.array(t), np.array(v)


def timing_diagram(rid, zoom_ms=(-2.0, 12.0), save=None, dpi=110, show_config=True, plan=None):
    """Draw the timing diagram of RID ``rid``; returns ``{"fig", "config", "saved"}``. ``save`` = folder ->
    ``timing_rid<RID>.png``.

    ``plan`` = dict to draw a PLANNED run from this RID's stored timing instead (before the new run has data):
    ``background`` (bool), ``drive`` (False = no drive), ``name`` (file / title tag) -> ``timing_plan_<name>.png``."""
    import matplotlib.pyplot as plt
    from edes.utils.plotting import big_plt_font, plot_ax
    big_plt_font()
    try:
        run = C.load_run(rid)
    except (FileNotFoundError, OSError):
        run = live_run(rid)                      # still running: schedule + board config
    cfg = config_summary(run)
    if plan:
        if "background" in plan:
            cfg["background"] = bool(plan["background"])
            on, off, _, _, _ = tip_levels(run, background=cfg["background"])
            cfg.update(tip_on_V=on, tip_off_V=off, tip_source="planned (computed from the arguments)")
            cfg["tip_note"] = _tip_note(cfg)
        if plan.get("drive") is False:
            cfg["drive"] = dict(cfg["drive"], amp=0.0)
    m = (C._select_events(run) or [None])[0]
    t_trig_ms = C.trigger_time_s(run, m) * 1e3
    rec = cfg["record_ms"] or (-50.0, 150.0)
    t0, t1 = rec[0] - 5, rec[1] + 5
    tt, tv = _tip_trace(cfg, t0, t1)
    aw = S.awg_wave(run)
    if aw is not None:
        edge = float(cfg["switch"].get("switch_delay_us") or 0) / 1e3
        rx = np.concatenate([[t0], edge + aw["t_s"] * 1e3, [t1]])
        ry = np.concatenate([[1.0], aw["rel_p"], [1.0]])
    else:
        rx, ry = np.array([t0, t1]), np.array([1.0, 1.0])
    bursts = [(b["t_on"] - t_trig_ms, b["t_off"] - t_trig_ms, b["gain"]) for b in S.drive_bursts(run, m)]
    if plan and plan.get("drive") is False:
        bursts = []
    pd, pd_note = cfg.get("pd"), None
    if pd and pd["gain"] > 0 and not bursts:
        g = (m or {}).get("ring") or {}
        forced = bool((m or {}).get("forced"))
        if g.get("pd_on_ms") is not None:
            on, how = float(g["pd_on_ms"]), "this event"
        elif forced:
            on, how = None, "forced window, no in-window trigger in this event"
        else:
            on, how = pd["nat_delay_ms"], "natural trigger (planned)"
        if on is not None:
            bursts = [(on, pd["stop_ms"], pd["gain"])]
        pd_note = ("param. drive %.2f MHz, amp %.3f, %s\nnatural: on at %.2f ms; forced: %.2f ms after\nthe in-window "
                   "trigger; off at %.0f ms\n[shown: %s]" % (pd["freq_MHz"], pd["gain"],
                   "DAC %d" % pd["dac"] if pd["dac"] is not None else "DAC 1 = NOT CONNECTED\n(no drive reached the trap)",
                   pd["nat_delay_ms"], pd["forced_delay_ms"], pd["stop_ms"], how))
    persist = float(cfg["persist_us"] or 0) / 1e3

    show_drive = bool(bursts) or bool(pd_note)            # no drive programmed -> no drive row (the drive line is disconnected)
    nrow = 4 if show_drive else 3
    fig, axs = plt.subplots(nrow, 2, figsize=(15, 10 if show_drive else 8), sharex="col", layout="constrained",
                            gridspec_kw={"width_ratios": [1.3, 1]})
    for col, xl in ((0, (t0, t1)), (1, zoom_ms)):
        a_det, a_tip, a_rf = axs[:3, col]
        a_drv = axs[3, col] if show_drive else None
        # (1) detection
        a_det.axvspan(rec[0], rec[1], color=REC_COLOR, alpha=0.35, lw=0, label="DDR4 record")
        if persist:
            a_det.axvspan(-persist, 0, color=DET_COLOR, alpha=0.6, lw=0, label="trigger condition (%g ms)" % persist)
        a_det.set_yticks([])
        a_det.set_ylabel("detection")
        # (2) tip (background: also the TTL a trap run would apply, dashed)
        if cfg["background"]:
            bt, bv = _tip_trace(dict(cfg, background=False, tip_on_V=cfg["tip_trap_on_V"],
                                     tip_off_V=cfg["tip_trap_off_V"]), t0, t1)
            plot_ax(a_tip, bt, bv, color="0.5", ls="--", lw=1.5,
                    label="tip-off TTL (as in a trap run)" if col == 0 else None)
        plot_ax(a_tip, tt, tv, color=TIP_COLOR, drawstyle="default",
                label=("tip applied (background)" if cfg["background"] else "tip applied") if col == 0 else None)
        a_tip.set_ylabel("tip [V]")
        lv = [v for v in (cfg["tip_on_V"], cfg["tip_off_V"], cfg["tip_trap_on_V"], cfg["tip_trap_off_V"])
              if v is not None]
        if lv:
            a_tip.set_ylim(min(lv) - 60, max(lv) + 60)
        if col == 0 and cfg["background"]:
            a_tip.legend(loc="upper right", fontsize=10)
        # (3) trap RF
        plot_ax(a_rf, rx, ry, color=RF_COLOR)
        a_rf.set_ylim(0, 1.15)
        a_rf.set_ylabel("trap RF\nP / P(V_hold)")
        # (4) drive
        if show_drive:
            dx, dy = [t0], [0.0]
            for u, v, g in bursts:
                dx += [u, u, v, v]
                dy += [0.0, g, g, 0.0]
            dx.append(t1)
            dy.append(0.0)
            plot_ax(a_drv, np.array(dx), np.array(dy), color=DRIVE_COLOR)
            a_drv.set_ylim(0, max([g for _, _, g in bursts] + [0.1]) * 1.25)
            a_drv.set_ylabel("drive\n(DAC amp)")

        axs[nrow - 1, col].set_xlabel("time after trigger [ms]")
        for ax in axs[:, col]:
            ax.axvline(0, color="k", ls="--", lw=1.2)
            ax.set_xlim(*xl)
    axs[0, 0].legend(loc="upper right", fontsize=11)
    axs[0, 0].set_title("whole record")
    axs[0, 1].set_title("zoom")
    # annotate the zoom panels
    a = cfg["awg"]
    fz = cfg.get("forced")
    if a and fz and fz.get("profile_json"):
        axs[2, 0].text(0.97, 0.66, "RF profile [ms, dB rel. P_load] %s (ramps linear in %s)\n"
                       "start %g ms after the tip-off TTL; VA table %s" % (
                           fz["profile_json"], fz["ramp"], fz["rf_delay_ms"], fz["va_cal"]),
                       transform=axs[2, 0].transAxes, ha="right", va="center", fontsize=9,
                       bbox=dict(fc="w", ec="none", alpha=0.8))
    elif a and fz:
        axs[2, 0].text(0.97, 0.66, "RF %+g dB for %s ms, then %+g dB for %s ms (rel. P_load, ramps linear in %s)\n"
                       "start %g ms after the tip-off TTL; VA table %s" % (
                           fz["P_low_db"], fz["t_low_ms"], fz["P_detect_db"], fz["t_detect_ms"], fz["ramp"],
                           fz["rf_delay_ms"], fz["va_cal"]),
                       transform=axs[2, 0].transAxes, ha="right", va="center", fontsize=10,
                       bbox=dict(fc="w", ec="none", alpha=0.8))
    elif a:
        axs[2, 1].text(0.99, 0.45, "V_hold %g V -> V_dip %g V (%+.1f dB, %s)\nAWG start = TTL edge, delay %g ms, down %g, "
                       "hold %g, up %g ms" % (a["V_hold"], a["V_dip"], a["dip_dB"], a["profile"], a["t_delay_ms"],
                                              a["t_down_ms"], a["t_dwell_ms"], a["t_up_ms"]),
                       transform=axs[2, 1].transAxes, ha="right", va="center", fontsize=10,
                       bbox=dict(fc="w", ec="none", alpha=0.8))
    d = cfg["drive"]
    if show_drive:
        if pd_note:
            axs[3, 1].text(0.99, 0.95, pd_note, transform=axs[3, 1].transAxes, ha="right", va="top", fontsize=9,
                           bbox=dict(fc="w", ec="none", alpha=0.8))
        else:
            axs[3, 1].text(0.99, 0.9, "drive OFF (amp 0)" if not bursts else
                       "%s MHz, amp %s, %s us x %s from +%s us" % (d["freq_MHz"], d["amp"], d["on_us"], d["repeats"],
                                                                  d["delay_us"]),
                       transform=axs[3, 1].transAxes, ha="right", va="top", fontsize=10,
                       bbox=dict(fc="w", ec="none", alpha=0.8))
    sw = cfg["switch"]
    axs[1, 1].text(0.99, 0.5, ("BACKGROUND: tip %s V, TTL -> %s V\n(trap ON level %s V never applied)"
                               % (cfg["tip_on_V"], cfg["tip_off_V"], cfg["tip_trap_on_V"]) if cfg["background"] else
                               ("tip off: TTL +%g ms, held to the next arm (past the window end)"
                                % (float(sw["switch_delay_us"] or 0) / 1e3)) if sw.get("hold") else
                               "tip off: TTL +%g ms for %g ms" % (float(sw["switch_delay_us"] or 0) / 1e3,
                                                                 float(sw["switch_on_us"] or 0) / 1e3)),
                   transform=axs[1, 1].transAxes, ha="right", va="center", fontsize=10,
                   bbox=dict(fc="w", ec="none", alpha=0.8))
    dc = ", ".join("%s %+g" % kv for kv in cfg["dc"].items() if kv[1])
    head = ("PLANNED %s (timing from RID %d)" % (plan.get("name", "run"), cfg["rid"])) if plan else (
        "RID %d timing%s" % (cfg["rid"], " (RUNNING: from the ARTIQ schedule + board config)" if run.get("live") else ""))
    tip_txt = ("tip held %g V (TTL -> %g V; trap ON %g V not applied)" % (cfg["tip_on_V"], cfg["tip_off_V"],
                                                                         cfg["tip_trap_on_V"])
               if cfg["background"] and None not in (cfg["tip_on_V"], cfg["tip_off_V"], cfg["tip_trap_on_V"])
               else "tip ON %s / OFF %s V" % (cfg["tip_on_V"], cfg["tip_off_V"]))
    fig.suptitle("%s (%s%s)\nring %s V, %s, Valon %s dBm | %s | trigger at %.2f ms in the record"
                 % (head, cfg["class"], ", BACKGROUND" if cfg["background"] else "", cfg["ring_V"],
                    tip_txt, cfg["valon_dBm"], dc or "DC 0", t_trig_ms), fontsize=13)
    out = {"fig": fig, "config": cfg, "saved": None}
    if save:
        d_out = os.path.expanduser(str(save))
        os.makedirs(d_out, exist_ok=True)
        p = os.path.join(d_out, ("timing_plan_%s.png" % plan.get("name", "run")) if plan else
                         "timing_rid%d.png" % cfg["rid"])
        fig.savefig(p, dpi=dpi)
        out["saved"] = p
    return out
