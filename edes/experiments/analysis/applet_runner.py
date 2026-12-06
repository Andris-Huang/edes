"""Run one analysis function on a run (RID) and save its figures, for the dashboard's
``analysis_viewer`` applet (artiq env), which cannot import the analysis (env e) itself.

    python -m edes.experiments.analysis.applet_runner MODULE:FUNCTION --rid 12663
        [--events 1,3] [--kw '{"band_mhz": [170, 180]}'] --out DIR [--rid-kw rid]

* calls ``FUNCTION(<rid>, events=[...], **kw)`` (``events`` only when given; ``--rid-kw NAME``
  passes the RID as that keyword instead of the first argument)
* figures: every matplotlib Figure in the return value (a Figure, a list / tuple of them, or a
  dict with Figure values, e.g. ``ft_v2``'s ``fig_freq`` / ``fig_time`` / ...); when there are
  none, every figure the function left open
* writes ``DIR/<i>_<name>.png`` and ``DIR/result.json``: {"status", "figures": [{"name", "png"}],
  "summary": the JSON-able scalars / short lists of a returned dict, "log": printed output,
  "seconds"}; on an exception ``status = "error"`` with the traceback (exit code 1)

A new analysis needs nothing here: any function that takes a RID and makes figures works, e.g.
``${artiq_applet}analysis_viewer --analysis edes.experiments.analysis.rfsoc_spectrum:ft_v1``.
"""
import argparse
import contextlib
import importlib
import io
import json
import os
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.figure import Figure   # noqa: E402


def _figures(obj, prefix=""):
    """[(name, Figure)] found in a return value (one level of nesting)"""
    out = []
    if isinstance(obj, Figure):
        out.append((prefix or "figure", obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, Figure):
                out.append((str(k), v))
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, Figure) for x in v):
                out += [("%s%d" % (k, i), f) for i, f in enumerate(v)]
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if isinstance(v, Figure):
                out.append(("%s%d" % (prefix or "figure", i), v))
    return out


def _jsonable(v, depth=0):
    """scalars, short lists and small dicts of them; None for anything else"""
    import numpy as np
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray) and v.size <= 16:
        return v.tolist()
    if isinstance(v, (list, tuple)) and len(v) <= 16 and depth < 2:
        r = [_jsonable(x, depth + 1) for x in v]
        return r if all(x is not None or y is None for x, y in zip(r, v)) else None
    if isinstance(v, dict) and len(v) <= 30 and depth < 2:
        r = {str(k): _jsonable(x, depth + 1) for k, x in v.items()}
        return {k: x for k, x in r.items() if x is not None}
    return None


def run(func_spec, rid, events=None, kw=None, out_dir=".", rid_kw=None, dpi=90):
    os.makedirs(out_dir, exist_ok=True)
    mod_name, _, fn_name = func_spec.partition(":")
    if not fn_name:
        raise ValueError("analysis must be MODULE:FUNCTION, got %r" % func_spec)
    kw = dict(kw or {})
    if events:
        kw["events"] = list(events)
    buf = io.StringIO()
    t0 = time.time()
    res = {"analysis": func_spec, "rid": rid, "events": events, "kw": kw}
    try:
        with contextlib.redirect_stdout(buf):
            fn = getattr(importlib.import_module(mod_name), fn_name)
            ret = fn(**{rid_kw: rid}, **kw) if rid_kw else fn(rid, **kw)
            figs = _figures(ret)
            if not figs:
                figs = [("figure%d" % n, plt.figure(n)) for n in plt.get_fignums()]
            saved = []
            for i, (name, f) in enumerate(figs):
                png = os.path.join(out_dir, "%02d_%s.png" % (i, "".join(
                    c if c.isalnum() or c in "-_" else "_" for c in name)))
                f.savefig(png, dpi=dpi)
                saved.append({"name": name, "png": png})
        summary = {}
        if isinstance(ret, dict):
            summary = {k: j for k, v in ret.items() if not isinstance(v, Figure)
                       for j in [_jsonable(v)] if j is not None}
        res.update(status="done", figures=saved, summary=summary)
    except Exception as e:
        res.update(status="error", error="%s: %s" % (type(e).__name__, e),
                   traceback=traceback.format_exc()[-4000:])
    finally:
        plt.close("all")
    res["log"] = buf.getvalue()[-6000:]
    res["seconds"] = time.time() - t0
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("analysis", help="MODULE:FUNCTION")
    ap.add_argument("--rid", type=int, required=True)
    ap.add_argument("--events", default="", help="comma separated event numbers")
    ap.add_argument("--kw", default="{}", help="JSON keyword arguments")
    ap.add_argument("--rid-kw", default=None, help="pass the RID as this keyword")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=90)
    a = ap.parse_args(argv)
    ev = [int(x) for x in a.events.split(",") if x.strip()] or None
    r = run(a.analysis, a.rid, ev, json.loads(a.kw), a.out, a.rid_kw, a.dpi)
    print(json.dumps({k: r[k] for k in ("status", "seconds") if k in r}))
    sys.exit(0 if r["status"] == "done" else 1)


if __name__ == "__main__":
    main()
