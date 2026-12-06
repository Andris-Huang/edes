# edes: project notes for Claude

## Standard RFSoC run analysis: `ft_v0` (frequency-time, version 0)

When asked to analyse / look at / "show" an RFSoC DDR4 run (an RID), use the standard analysis unless told otherwise:

```python
import edes.experiments.analysis.rfsoc_spectrum as S
out = S.ft_v0(12405)                          # every event of the run
out = S.ft_v0(12405, noise=12400, events=[1, 2], zoom_t=(9, 11), save="/home/electron/data/<name>_MMDDYYYY")
```

It always shows:
1. the full frequency spectrum (LO ± fs/2, every event overlaid, band shaded),
2. the zoomed in-band spectrum (`band_mhz`, default 170–180 MHz, ± 20 %),
3. the full time-domain in-band power, one row per event,
4. the zoomed time-domain in-band power (`zoom_t`, or a `zoom_width`-wide window around each event's highest
   running mean).

Preferences:
- Time-domain data: **linear power in nW** by default (ADC scale, `counts2_to_w`: full scale 32768 counts = 1 V
  into 50 Ω), not dB. Spectra in dBm on the same ADC scale. `db=True` only when asked.
- Captures with no data (the fetcher's gap covers the whole record) are skipped automatically
  (`sa_rfsoc_corr._select_events`).
- Defaults: RBW 10 kHz, full trace 3000 samples/pt (5.4 us), zoom 2 ms at 100 samples/pt, drive-ON spans shaded.
- Figures go to `/home/electron/data/<name>_MMDDYYYY/`, never inside the repo.
- A new version of the analysis gets a new name (`ft_v1`, ...); keep `ft_v0` unchanged so older results reproduce.

### Where the RFSoC data is
New sessions are fetched to `/home/electron/data/RFSoc_data`; older ones were moved to the LaCie drive
`/media/electron/LaCie/experiment/RFSoc_data` (2026-11-20). `C.load_run` looks for a run's session dir in
`C.rfsoc_data_roots()` = `RFSOC_DATA` (default folder) then `RFSOC_DATA_BACKUP` (LaCie; `:`-separated list, skipped
when not mounted); `run["rfsoc"]["fetch_dir_moved"]` marks a moved one. A session in both places: the first COMPLETE copy is used
(a half-done copy back to the PC is passed over). Captures in the manifest whose .npz is missing or still arriving are
skipped (`_select_events`). An unreadable ARTIQ .h5 (e.g. 12641, truncated) loads from the RFSoC folder alone (no
ARTIQ args). The ft browser scans both folders, but prewarms only runs read from the PC (filter `stored=PC|backup`).

### Pre-trigger in DDR4 records (t=0 is NOT always the trigger)
DDR4-ring captures (persist trigger, from 2026-11-16) keep data from before the trigger: RIDs 12403-12435 = 10 ms
before + 140 ms after (`ring_pre_us` 9 ms + 1 ms persist), RID 12439 = 50 ms before. The drive sequence starts at
the trigger (first burst `pulse_initial_delay_us` later, e.g. 12 ms). Never hard-code this: use
`C.trigger_time_s(run, m)` / `S.trigger_time_s` (read per capture from the manifest `ring.i_confirm_end`, config
fallback, 0.0 for older captures that start at the trigger). `windows_from_pulse`, the "programmed" drive spans and
`_pulse_waveform` already add it; ft_v1 draws it as a red dashed line.

### ft_v1 and the interactive browser
`ft_v1` = ft_v0 + figure 3: full and in-band spectrum of ONLY a chosen time window (`fft_t="zoom"` tracks each
event's time zoom, default; `(t0, t1)`; `None` = off), shaded amber on the time panels. Its time zoom is exactly
peak ± zoom_width/2 (`zoom_peak="mean"` running mean, or `"max"`), or `zoom_t=(t0, t1)`. ft_v0 is unchanged.
Noise reference: `noise=` RID / list of RIDs / list of `(rid, [events])` / `"self"`, `noise_events=[...]`,
`noise_t=(t0, t1)` (e.g. `noise="self", noise_t=(0, 9)` = the pre-trigger part). `rid` may be a list of
`(rid, [events])` for a cross-run overlay. Per-event spectrum window: `fft_t_events={1: (9, 11), (12439, 2): (50, 55), 4: "zoom", 5: None}`
(other events use `fft_t`); in the browser: drag across a time panel (double-click = clear),
or the "per event" field (`12405:1=9,11; 4=20,25`).

### ft_v2: out-of-band excitation + real-signal test
`S.ft_v2(rid, det_t="trigger", base_t=None, snr_min=1.3, oob_tol=0.05, oob_guard_mhz=5, **ft_v1_kwargs)` = ft_v1
(figures 1-3) + figure 4. One short-time FFT per record (`inout_band_trace`, blocks of `decimation` samples, Hann)
gives in-band power and the TOTAL out-of-band power (everything outside band ± guard within 90 % of Nyquist, ~478 MHz).
Detection window = the trigger condition (`rfsoc_persist_us` before the trigger; records without pre-trigger: the
time zoom); baseline = pre-trigger part 5 ms clear of the trigger. Real signal = SNR = P_in(det)/P_in(base) >= snr_min
AND |P_oob(det)/P_oob(base) - 1| <= oob_tol (verdicts signal / broadband / below SNR; also ΔP_oob/ΔP_in = `leak`).
`out["oob"]` has the numbers. The browser runs ft_v2.
`noise=` (RID / list / `(rid, [events])`) also overlays the background's in-band power TRACE, each capture aligned at its
own trigger and averaged over captures (grey; `bg_trace=False` turns it off): figure 2 in power_unit, figure 4 relative to
its own baseline; `out["bg_trace"]`. Drive-off runs: pass `show_drive=None` (the measured-drive detector flags noise).
AWG-driven trap-RF attenuator runs (`FeedbackWithRFSoCTTLAWG(Persist)`, e.g. 12343-12380, 12596+): ft_v2 (`awg=True`)
draws the ZX73 curve on every figure-2 time panel (black, right axis = trap-RF power / power at V_hold, linear, in-situ
calibration), from the h5 datasets `awg_wave_t_s`/`awg_wave_V` placed at the trigger (= the tip-off TTL that starts the
AWG); `S.awg_wave(run)` reads it, `e["awg"]` summarises it.

Background runs (`is_background`: tip held at the trap OFF level, e.g. 550 V with the TTL stepping it to 520 V; the
trap ON level FET_V_nominal is never applied, so no electrons are expected) are tagged by ft_v2 (`mark_bg=True`; ft_v1
default off): "RID n BACKGROUND" in every label, a run-kind line in every figure title, "(BACKGROUND run: no electrons,
a false trigger)" next to a "signal" verdict; `out["run_kind"]`, `out["oob"][i]["background"]`. Always quote the APPLIED
tip levels (`C.run_kind(run)` / `C.tip_levels(run)`, from the h5 `tip_hv_V_on/off`), never FET_V_nominal, for a run.

`python -m edes.experiments.analysis.ft_browser 12403-12435 [--labels labels.json] [--port 8765]` (env `e`)
serves http://127.0.0.1:8765/: click through the usable events of every run in the range, change any ft_v1
parameter, overlay ticked events, "Select all (run all)" / "All off"; results cached in
`/home/electron/data/ft_browser_cache/`, "Save PNGs" copies to `/home/electron/data/ft_browser_MMDDYYYY/`.
No restart for new data: every page reload (or "↻ runs") re-reads runs whose RFSoC data changed, and an open-ended
range (`12443-12499,12502-`) or `--follow` also adds RIDs that appear later; new events are outlined green and
prewarmed. The labels file is re-read when it changes (living file: `/home/electron/data/ft_browser_cache/labels.json`).
Sidebar: runs grouped per day (expanders); filter box with name/value suggestions over every scalar ARTIQ argument
(Ex, U2, ...; aliases ring / tip_V / valon / drive; `kind=background|trap`) and the per-event ft_v2 numbers (verdict, snr, oob_ratio, leak),
e.g. `U2=-0.4|-0.6, verdict=signal`; sort by any of them. "setup" per RID pops up the schematic from
`setup_configs/INDEX.md` (RID range -> folder).

### VNA records (NanoVNA, 2026-11-24)
Live viewer: dashboard applet "VNA live" (Tools; `artiq/src/artiq/applets/vna_live.py`, VNA read by
`edes.modules.VNA.vna_stream` in env e) or `python -m edes.modules.VNA.live_sparam` (key `s` / Save button).
Save (`edes/modules/VNA/vna_record.py` + `vna_save_dialog.py`) asks for the instrument
(`setup_configs/components/<name>.json`), port coupling, hot-end connection (+ target component), conditions,
then writes `/home/electron/data/VNA_data/artiq_<RID>_<YYYYMMDD>_<HHMMSS>/` (sparam.csv/.npz incl. raw uncorrected
sweeps, meta.json, sparam_rid<RID>.png), submits the ARTIQ run `VNARecord` (pipeline `vna`, no hardware) for the RID
(datasets `vna.*`, indexed by run_db: `python run_db.py vna`), and appends the measurement to the instrument JSON.
Master down -> `VNA_data/pending_<stamp>/`, later `python -m edes.modules.VNA.vna_record register <dir>`.

### Timing diagram of a run
`edes.experiments.analysis.timing_diagram.timing_diagram(RID, save=dir)` -> `timing_rid<RID>.png`: detection (trigger
condition + DDR4 record), tip ON/OFF level, trap RF P/P(V_hold) from the stored AWG waveform, drive bursts, on one axis
relative to the trigger (whole record + zoom); `config_summary(RID)` = the same settings as a dict. Make one for every
experiment (user, 2026-11-20).
