"""NanoVNA stream worker for the dashboard applet ``vna_live`` (2026-11-24).

The applets run in the artiq env (Python 3.8), pynanovna needs env e, so the applet starts this process and
talks to it with JSON lines:

  stdin  (commands)  {"cmd": "sweep", "start": Hz, "stop": Hz, "points": n}
                     {"cmd": "cal", "path": "/....cal" | "auto" | "none"}
                     {"cmd": "quit"}                         (EOF on stdin = quit as well)
  stdout (events)    {"type": "hello", "valid_points": [...], "info": {...}}
                     {"type": "cal", "path": ..., "lo": Hz, "hi": Hz, "points": n, "warning": ...}
                     {"type": "sweep", "start", "stop", "points", "f", "s11", "s21", "raw11", "raw21"}
                         (arrays = base64 of float64 / complex128 little endian; raw = uncorrected)
                     {"type": "log" | "error", "msg": ...}

The calibration is applied on the computer, exactly as in live_sparam.py (pynanovna corrects every sweep).

    /home/electron/miniconda3/envs/e/bin/python -m edes.modules.VNA.vna_stream --start 150 --stop 200
"""
import argparse
import base64
import json
import logging
import os
import queue
import sys
import threading
import time

import numpy as np

from edes.modules.VNA.live_sparam import CAL_DIR, cal_file_range, pick_calibration, snap_points

_out_lock = threading.Lock()


def emit(**msg):
    with _out_lock:
        sys.stdout.write(json.dumps(msg, default=_json_default) + "\n")
        sys.stdout.flush()


def _json_default(o):
    if isinstance(o, (set, frozenset, tuple)):
        return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


class Worker:
    def __init__(self, start, stop, points, cal, vna_index):
        import pynanovna
        from pynanovna.calibration import calibration
        self._Calibration = calibration.Calibration
        self.vna = pynanovna.VNA(vna_index=vna_index, logging_level="critical")
        logging.disable(logging.CRITICAL)        # pynanovna logs every uncalibrated sweep; we report via emit()
        if not getattr(self.vna, "connected", False) or not self.vna.is_connected():
            raise RuntimeError("No NanoVNA found. Plugged in, powered on, not held open by another program "
                               "(live_sparam.py, NanoVNA-Saver, a notebook)?")
        self.valid = sorted(getattr(self.vna.vna, "valid_datapoints", ()) or ())
        self.start, self.stop = float(start), float(stop)
        self.points = snap_points(int(points), self.valid)
        self.cmds = queue.Queue()
        self.raw = (None, None)
        self.cal_req = cal or "auto"
        orig = self.vna._apply_calibration

        def wrapped(r11, r21, f):
            self.raw = (np.array(r11, dtype=complex), np.array(r21, dtype=complex))
            return orig(r11, r21, f)

        self.vna._apply_calibration = wrapped
        try:
            info = self.vna.info()
        except Exception:
            info = None
        emit(type="hello", valid_points=self.valid, info=info, points=self.points)
        self.load_cal(self.cal_req)

    def load_cal(self, req):
        self.cal_req = req
        warning = None
        path = None
        if req == "auto":
            try:
                path = pick_calibration(self.start, self.stop)
            except FileNotFoundError as e:
                warning = str(e) + " -> running UNCALIBRATED"
        elif req and req != "none":
            path = req
        if path:
            try:
                self.vna.calibration = self._Calibration()
                self.vna.load_calibration(path)
                lo, hi, n = cal_file_range(path)
                if self.start < lo or self.stop > hi:
                    warning = ("sweep %.3f-%.3f MHz is outside the calibrated range %.3f-%.3f MHz: points "
                               "outside are NOT trustworthy" % (self.start / 1e6, self.stop / 1e6, lo / 1e6, hi / 1e6))
                emit(type="cal", path=os.path.abspath(path), lo=lo, hi=hi, points=n, warning=warning)
                return
            except Exception as e:
                warning = "calibration %s not loaded (%r) -> running UNCALIBRATED" % (path, e)
        self.vna.calibration = self._Calibration()          # no correction
        emit(type="cal", path=None, lo=None, hi=None, points=None, warning=warning or "no calibration")

    def apply_sweep(self):
        self.vna.set_sweep(self.start, self.stop, self.points)

    def read_stdin(self):
        for line in sys.stdin:
            try:
                self.cmds.put(json.loads(line))
            except ValueError:
                emit(type="error", msg="bad command %r" % line[:200])
        self.cmds.put({"cmd": "quit"})

    def handle(self, c):
        """returns False to quit"""
        cmd = c.get("cmd")
        if cmd == "quit":
            return False
        if cmd == "sweep":
            self.start, self.stop = float(c["start"]), float(c["stop"])
            self.points = snap_points(int(c.get("points") or self.points), self.valid)
            self.apply_sweep()
            if self.cal_req == "auto":
                self.load_cal("auto")                       # the newest file covering the new range
            else:
                self.load_cal(self.cal_req)                 # re-check the range warning
        elif cmd == "cal":
            self.load_cal(c.get("path") or "auto")
        return True

    def run(self):
        threading.Thread(target=self.read_stdin, daemon=True).start()
        self.apply_sweep()
        alive = True
        while alive:
            stream = self.vna.stream()
            got = False
            try:
                for s11, s21, f in stream:
                    got = True
                    f = np.asarray(f, dtype=float)
                    r11, r21 = self.raw
                    self.raw = (None, None)
                    msg = dict(type="sweep", start=self.start, stop=self.stop, points=len(f),
                               f=b64(f, "<f8"), s11=b64(s11, "<c16"), s21=b64(s21, "<c16"))
                    if r11 is not None and len(r11) == len(f):
                        msg.update(raw11=b64(r11, "<c16"), raw21=b64(r21, "<c16"))
                    emit(**msg)
                    if not self.cmds.empty():
                        break
            finally:
                stream.close()
            while not self.cmds.empty():
                if not self.handle(self.cmds.get()):
                    alive = False
                    break
            if alive and not got:
                emit(type="log", msg="data stream stopped, restarting in 1 s")
                time.sleep(1)
                self.apply_sweep()

    def close(self):
        try:
            self.vna.kill()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=float, default=150.0, help="MHz")
    ap.add_argument("--stop", type=float, default=200.0, help="MHz")
    ap.add_argument("--points", type=int, default=301)
    ap.add_argument("--cal", default="auto", help="'auto' (newest file in calibration_files covering the range), "
                                                  "'none', or a .cal path")
    ap.add_argument("--vna-index", type=int, default=0)
    a = ap.parse_args()
    try:
        w = Worker(a.start * 1e6, a.stop * 1e6, a.points, a.cal, a.vna_index)
    except Exception as e:
        emit(type="error", msg=str(e), fatal=True)
        sys.exit(1)
    try:
        w.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        emit(type="error", msg="worker stopped: %r" % (e,), fatal=True)
    finally:
        w.close()


if __name__ == "__main__":
    main()
