"""Runs on the Windows PC under ADS's bundled Python: build schematic cells in an ADS workspace from a JSON spec.

    python.exe de_cells.py spec.json

Spec (written by edes.modules.ADS.hemt_cells):
  {"workspace": "D:\\electron_circuits_lib", "library": "detection_circuits", "replace": [cell names allowed to be rebuilt],
   "netlist_dir": "<dir for generated netlists>",
   "cells": [{"name": ..., "netlist": bool,
              "symbol": true | {"pins": {"D": [x, y], ...}, "lines": [[[x, y], ...], ...], "polygons": [...],
                                "texts": [["HEMT", [x, y], height], ...]},     # true = ADS auto box symbol
              "vars": {"VGS": "-0.55", ...}, "var_xy": [x, y],
              "ports": [{"name": "D", "num": 1, "xy": [x, y]}],             # subcircuit pins (terms)
              "instances": [{"lib", "cell", "name", "xy": [x, y], "angle": 0, "params": {name: value},
                             "nets": [intended net of term 1, term 2, ...]}],   # checked, not drawn
              "wires": [["Rin.2", [x, y], "Cbyp.1"] | {"pts": [...], "hv": "vh", "label": "G"}],
              "grounds": ["Cbyp.2", [x, y], ...]}]}

Drawing: every wire is an orthogonal polyline through its points; a point is [x, y] or "Inst.N" (pin of term number N,
or "Inst.name"). Two consecutive points that are not aligned get a corner, horizontal first ("hv", default) or
vertical first ("vh"). All polylines are split at every junction (wire end, pin, port, ground) so wires only ever
meet at end points. "label" names the net (on its first segment; "hidden": true = invisible label). Headless ADS
only extracts wire connectivity when a label is added, so every cell needs at least one (labelled wires are drawn
last). A ground symbol (pointing down) sits on each "grounds" point. After drawing, the connectivity found by ADS (pin -> net) is compared with the intended "nets" of
every instance (and the ports); a mismatch aborts the build before saving. A cell that already exists is only rebuilt
when it is in "replace".
"""
import json
import sys
import traceback
from pathlib import Path

import keysight.ads.de as de
from keysight.ads.de import db_uu as db

EPS = 1e-6


def _term_no(pin):
    try:
        return pin.inst_term.get_inst_term_number()
    except Exception:
        return None


def _pin_xy(pin):
    b = pin.bbox
    return round((b.x1 + b.x2) / 2, 6), round((b.y1 + b.y2) / 2, 6)


def _pins_by_number(inst):
    return sorted(inst.inst_pins, key=lambda p: (_term_no(p) if _term_no(p) is not None else 99, p.inst_term.get_inst_term_name()))


def _resolve(pt, placed):
    if isinstance(pt, str):
        iname, pin = pt.rsplit('.', 1)
        inst = placed[iname]
        for p in inst.inst_pins:
            if (pin.isdigit() and _term_no(p) == int(pin)) or p.inst_term.get_inst_term_name() == pin:
                return _pin_xy(p)
        raise KeyError(f'{pt}: no such pin; pins ' + ', '.join(f"{p.inst_term.get_inst_term_name()}#{_term_no(p)}" for p in inst.inst_pins))
    return round(float(pt[0]), 6), round(float(pt[1]), 6)


def _polyline(pts, hv):
    out = [pts[0]]
    for p in pts[1:]:
        q = out[-1]
        if abs(p[0] - q[0]) > EPS and abs(p[1] - q[1]) > EPS:
            out.append((p[0], q[1]) if hv == 'hv' else (q[0], p[1]))
        out.append(p)
    return out


def _on_inside(p, a, b):
    if abs(a[0] - b[0]) < EPS:                                   # vertical segment
        return abs(p[0] - a[0]) < EPS and min(a[1], b[1]) + EPS < p[1] < max(a[1], b[1]) - EPS
    return abs(p[1] - a[1]) < EPS and min(a[0], b[0]) + EPS < p[0] < max(a[0], b[0]) - EPS


def _segments(polys, extra_nodes):
    """Split polylines into 2-point segments, cut at every junction point."""
    segs = []
    for poly, label in polys:
        for k, (a, b) in enumerate(zip(poly[:-1], poly[1:])):
            if abs(a[0] - b[0]) > EPS and abs(a[1] - b[1]) > EPS:
                raise ValueError(f'diagonal segment {a} -> {b}')
            if max(abs(a[0] - b[0]), abs(a[1] - b[1])) > EPS:
                segs.append([a, b, label if k == 0 else None])
    nodes = set(extra_nodes) | {s[0] for s in segs} | {s[1] for s in segs}
    out = []
    for a, b, label in segs:
        cut = sorted((p for p in nodes if _on_inside(p, a, b)), key=lambda p: abs(p[0] - a[0]) + abs(p[1] - a[1]))
        chain = [a, *cut, b]
        for k, (u, v) in enumerate(zip(chain[:-1], chain[1:])):
            out.append((u, v, label if k == 0 else None))
    return out


def _net_of(pin):
    for get in (lambda: pin.net, lambda: pin.inst_term.net, lambda: pin.get_net()):
        try:
            n = get()
            if n is not None:
                return n.name
        except Exception:
            pass
    return None


def _check_connectivity(d, c, placed, log):
    """Compare the drawn connectivity with the intended nets (as a partition of pins; names do not matter)."""
    want, got = {}, {}
    for inst in c['instances']:
        if not inst.get('nets'):
            continue
        for p, net in zip(_pins_by_number(placed[inst['name']]), inst['nets']):
            key = f"{inst['name']}.{_term_no(p)}"
            want.setdefault(net, set()).add(key)
            n = _net_of(p)
            if n is None:
                log.append('  (connectivity check skipped: pin nets not readable)')
                return
            got.setdefault(n, set()).add(key)
    for port in c.get('ports', []):
        want.setdefault(port['name'], set()).add('port:' + port['name'])
        t = d.find_term(port['name'])
        got.setdefault(t.net.name, set()).add('port:' + port['name'])
    W = {frozenset(v) for v in want.values()}
    G = {frozenset(v) for v in got.values()}
    if W != G:
        raise RuntimeError(f"{c['name']}: drawn connectivity differs from the intended nets\n  missing: "
                           + '; '.join(sorted(','.join(sorted(s)) for s in W - G)) + '\n  found:   '
                           + '; '.join(sorted(','.join(sorted(s)) for s in G - W)))
    log.append(f"  {c['name']}: connectivity OK ({len(W)} nets)")


def _draw_symbol(s, sch, sym):
    from keysight.ads.de.experimental import generate_symbol as G
    G.de_generate_symbol_ex(s, sch, 1.0, 1.0, replace=True)      # gives the right terms and the symbol layers
    if sym is True:
        return
    line_l = text_l = font = None
    for sh in s.shapes:
        if type(sh).__name__ == 'Line' and line_l is None:
            line_l = sh.layer_id
        if type(sh).__name__ == 'Text' and text_l is None:
            text_l = sh.layer_id
            font = getattr(sh, 'font_name', None)
    terms = {t.name: t.number for t in s.terms}
    if set(terms) != set(sym['pins']):
        raise RuntimeError(f'symbol pins {sorted(sym["pins"])} != schematic ports {sorted(terms)}')
    s.clear_design()
    for name, xy in sym['pins'].items():
        t = s.add_numbered_term(s.find_or_add_net(name), name, int(terms[name]))
        s.add_pin(t, s.add_dot_for_pin(tuple(xy)))
    for ln in sym.get('lines', []):
        s.add_line(line_l, [tuple(p) for p in ln])
    for pg in sym.get('polygons', []):
        s.add_polygon(line_l, [tuple(p) for p in pg])
    for txt, xy, h in sym.get('texts', []):
        s.add_text(text_l, txt, tuple(xy), font or 'Arial For CAE', h)


def build_cell(lib, c, replace, log):
    name = f"{lib}:{c['name']}:schematic"
    exists = True
    try:
        d = db.open_design(name, db.DesignMode.WRITE)
    except Exception as e:
        if 'lock' in str(e).lower():
            raise RuntimeError(f"{name} is locked: close it in the ADS GUI (or close the workspace) and rebuild") from e
        exists = False
    if exists:
        if c['name'] not in replace:
            raise RuntimeError(f"{name} exists and is not in the replace list")
        d.clear_design()
    else:
        d = db.create_schematic(name)
    placed = {}
    for inst in c['instances']:
        i = d.add_instance((inst['lib'], inst['cell'], 'symbol'), tuple(inst['xy']), name=inst.get('name'),
                           angle=inst.get('angle', 0))
        for k, v in inst.get('params', {}).items():
            i.parameters[k].value = [str(x) for x in v] if isinstance(v, list) else str(v)
        placed[inst['name']] = i
        if inst.get('nets') is not None and inst['nets'] and len(inst['nets']) != len(list(i.inst_pins)):
            raise RuntimeError(f"{c['name']}/{i.name}: {len(list(i.inst_pins))} pins but {len(inst['nets'])} nets given")
    # ports
    port_xy = []
    for port in c.get('ports', []):
        xy = tuple(port['xy'])
        t = d.add_numbered_term(d.find_or_add_net(port['name']), port['name'], int(port['num']))
        d.add_pin(t, d.add_pin_fig_for_term_type(db.TermType.INPUT_OUTPUT, xy))
        port_xy.append(xy)
    # wires
    polys = []
    for w in c.get('wires', []):
        w = w if isinstance(w, dict) else dict(pts=w)
        label = (w['label'], bool(w.get('hidden'))) if w.get('label') else None
        polys.append((_polyline([_resolve(p, placed) for p in w['pts']], w.get('hv', 'hv')), label))
    gnd_xy = [_resolve(g, placed) for g in c.get('grounds', [])]
    for xy in gnd_xy:
        d.add_instance(('ads_rflib', 'GROUND', 'symbol'), xy, name=None, angle=-90)
    pin_xy = [_pin_xy(p) for i in placed.values() for p in i.inst_pins]
    segs = _segments(polys, pin_xy + port_xy + gnd_xy)
    # Headless ADS only works out wire connectivity when a wire label is added (it then re-extracts the whole design
    # and replaces the wire objects), so: all plain segments first, labelled ones last (label right after its wire).
    if not any(label for _, _, label in segs):
        raise RuntimeError(f"{c['name']}: needs at least one wire label (can be hidden) to extract connectivity")
    for a, b, label in sorted(segs, key=lambda s: s[2] is not None):
        w = d.add_wire([a, b])
        if label:
            lab = w.add_wire_label(label[0], ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            if label[1]:
                lab.is_visible = False
    if c.get('vars'):
        v = d.add_var_instance(tuple(c.get('var_xy', (-6, 6))), name='VAR1')
        for k, val in c['vars'].items():
            v.vars[k] = str(val)
        for k in list(v.vars.keys()):
            if k not in c['vars']:
                del v.vars[k]
    log.append(f"  {c['name']}: {len(placed)} instances, {len(segs)} wire segments, {len(gnd_xy)} grounds")
    _check_connectivity(d, c, placed, log)
    d.save_design()
    log.append(f"saved {name} ({'rebuilt' if exists else 'new'})")
    if c.get('symbol'):
        sname = f"{lib}:{c['name']}:symbol"
        try:
            s = db.open_design(sname, db.DesignMode.WRITE); s.clear_design()
        except Exception:
            s = db.create_symbol(sname)
        _draw_symbol(s, d, c['symbol'])
        s.save_design()
        log.append(f"saved {sname}")
    return d


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    log = []
    ws = de.open_workspace(spec['workspace'])
    try:
        lib = spec['library']
        if lib not in ws.writable_library_names:
            raise RuntimeError(f"library {lib} not writable; writable: {list(ws.writable_library_names)}")
        out = Path(spec['netlist_dir']); out.mkdir(parents=True, exist_ok=True)
        for c in spec['cells']:
            d = build_cell(lib, c, set(spec.get('replace', [])), log)
            if c.get('netlist'):
                net = d.generate_netlist()
                (out / f"{c['name']}.net").write_text(net)
                log.append(f"netlist {c['name']}.net ({len(net)} chars)")
    except Exception:
        log.append('ERROR ' + traceback.format_exc())
        print('\n'.join(log)); ws.close(); sys.exit(2)
    ws.close()
    print('\n'.join(log))


if __name__ == '__main__':
    main(sys.argv[1])
