"""Save dialog of the VNA viewers (live_sparam.py and the dashboard applet vna_live): asks what was measured
and how, then ``vna_record.record`` does the saving. PyQt5, Python 3.8 compatible.

Fields: instrument (setup_configs/components/<name>.json, "New..." creates one), traces, port coupling
(pin coupled / coil coupled / anything typed, remembered), hot-end connection (Connected to trap / open /
anything typed, remembered) + the component it is connected to, conditions, notes; the calibration file
of the trace is shown and always recorded.
"""
import os

from PyQt5 import QtCore, QtWidgets

from edes.modules.VNA import vna_record as R


class SaveDialog(QtWidgets.QDialog):
    def __init__(self, snap, parent=None, instrument=None):
        super().__init__(parent)
        self.setWindowTitle("Save VNA trace as an ARTIQ run")
        self.setMinimumWidth(620)
        self.snap = snap
        opts = R.load_options()
        last = opts.get("last") or {}
        form = QtWidgets.QFormLayout()

        # instrument
        self.inst = QtWidgets.QComboBox()
        self.inst.setEditable(False)
        new = QtWidgets.QPushButton("New...")
        new.setToolTip("create setup_configs/components/<name>.json (geometry / designed values to fill in later)")
        new.clicked.connect(self._new_instrument)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.inst, 1)
        row.addWidget(new)
        form.addRow("Instrument (DUT)", row)
        self.inst_path = QtWidgets.QLabel()
        self.inst_path.setStyleSheet("color: gray;")
        self.inst_path.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        form.addRow("", self.inst_path)
        self.inst.currentIndexChanged.connect(self._inst_changed)
        self._fill_instruments(instrument or last.get("instrument"))

        # traces
        self.params = {}
        prow = QtWidgets.QHBoxLayout()
        shown = snap.get("params_shown") or ["S11", "S21"]
        for p in ("S11", "S21"):
            cb = QtWidgets.QCheckBox(p)
            cb.setChecked(p in (last.get("params") or shown))
            self.params[p] = cb
            prow.addWidget(cb)
        prow.addStretch(1)
        form.addRow("Measured", prow)

        # configuration
        self.coupling = self._combo(opts["port_coupling"], last.get("port_coupling"))
        form.addRow("Port coupling", self.coupling)
        self.hot = self._combo(opts["hot_end"], last.get("hot_end"))
        form.addRow("Hot end", self.hot)
        self.target = QtWidgets.QComboBox()
        self.target.setEditable(True)
        self.target.addItem("")
        for name, path, kind in R.list_components():
            self.target.addItem(path)
        if last.get("hot_end_target"):
            self.target.setEditText(last["hot_end_target"])
        self.target.lineEdit().setPlaceholderText("component JSON / folder the hot end goes to (e.g. the trap)")
        browse = QtWidgets.QPushButton("Browse...")
        browse.clicked.connect(self._browse_target)
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(self.target, 1)
        trow.addWidget(browse)
        self.target_box = QtWidgets.QWidget()
        self.target_box.setLayout(trow)
        trow.setContentsMargins(0, 0, 0, 0)
        form.addRow("  connected to", self.target_box)
        self.hot.currentTextChanged.connect(self._hot_changed)
        self._hot_changed(self.hot.currentText())

        self.conditions = QtWidgets.QLineEdit(last.get("conditions") or "")
        self.conditions.setPlaceholderText("e.g. room temperature, in air / 4 K, in the fridge")
        form.addRow("Conditions", self.conditions)
        self.notes = QtWidgets.QLineEdit()
        form.addRow("Notes", self.notes)

        cal = snap.get("cal_path") or "(none)"
        cl = QtWidgets.QLabel(cal)
        cl.setWordWrap(True)
        cl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        form.addRow("Calibration", cl)
        fit = snap.get("fit") or {}
        if fit.get("f0_Hz"):
            txt = "f0 = %.4f MHz   Ql = %s   Qc = %s   Qi = %s   (%s-coupled assumed)" % (
                fit["f0_Hz"] / 1e6, R._fmt(fit.get("Ql")), R._fmt(fit.get("Qc")), R._fmt(fit.get("Qi")),
                fit.get("coupling_branch"))
        else:
            txt = "no resonance fit"
        form.addRow("Fit", QtWidgets.QLabel(txt))
        self.update_measured = QtWidgets.QCheckBox("write this f0 / Q into the instrument's \"measured\" values")
        self.update_measured.setChecked(bool(last.get("update_measured", True)) and bool(fit.get("f0_Hz")))
        self.update_measured.setEnabled(bool(fit.get("f0_Hz")))
        form.addRow("", self.update_measured)
        form.addRow("", QtWidgets.QLabel(
            "<span style='color:gray'>data -> %s/artiq_&lt;RID&gt;_&lt;time&gt;/, ARTIQ run VNARecord "
            "(pipeline vna), run_db</span>" % R.VNA_ROOT))

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    # -- helpers ---------------------------------------------------------------------------------------- #
    @staticmethod
    def _combo(items, current):
        c = QtWidgets.QComboBox()
        c.setEditable(True)
        c.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        c.addItems(items)
        c.lineEdit().setPlaceholderText("pick or type a new one")
        if current:
            c.setEditText(current)
        return c

    def _fill_instruments(self, select=None):
        self.inst.blockSignals(True)
        self.inst.clear()
        for name, path, kind in R.list_components():
            self.inst.addItem("%s   [%s]" % (name, kind) if kind else name, (name, path))
        self.inst.blockSignals(False)
        idx = 0
        for i in range(self.inst.count()):
            if self.inst.itemData(i)[0] == select:
                idx = i
        if self.inst.count():
            self.inst.setCurrentIndex(idx)
        self._inst_changed()

    def _inst_changed(self, *_):
        d = self.inst.currentData()
        self.inst_path.setText(d[1] if d else "no instrument yet: click New... (e.g. Helical_resonator_v1)")

    def _new_instrument(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "New instrument", "Name (e.g. Helical_resonator_v1):")
        if not ok or not name.strip():
            return
        kind, ok = QtWidgets.QInputDialog.getItem(self, "New instrument", "Kind:", R.KINDS, 0, True)
        if not ok:
            return
        try:
            R.new_component(name.strip(), kind.strip() or "other")
        except FileExistsError:
            QtWidgets.QMessageBox.information(self, "New instrument", "%s exists already: selected." % name)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "New instrument", str(e))
            return
        self._fill_instruments(name.strip())
        self.target.addItem(R.component_path(name.strip()))

    def _browse_target(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Component the hot end is connected to",
                                                     R.COMPONENTS_DIR, "JSON (*.json);;All files (*)")
        if p:
            self.target.setEditText(p)

    def _hot_changed(self, text):
        self.target_box.setEnabled(text.strip().lower() not in ("open", ""))

    def _accept(self):
        if self.inst.currentData() is None:
            QtWidgets.QMessageBox.warning(self, "Save", "Choose the instrument (or create one with New...).")
            return
        if not any(cb.isChecked() for cb in self.params.values()):
            QtWidgets.QMessageBox.warning(self, "Save", "Tick at least one of S11 / S21.")
            return
        if not self.coupling.currentText().strip() or not self.hot.currentText().strip():
            QtWidgets.QMessageBox.warning(self, "Save", "Fill in the port coupling and the hot-end connection.")
            return
        self.accept()

    def choices(self):
        hot = self.hot.currentText().strip()
        return {
            "instrument": self.inst.currentData()[0],
            "params": [p for p, cb in self.params.items() if cb.isChecked()],
            "port_coupling": self.coupling.currentText().strip(),
            "hot_end": hot,
            "hot_end_target": (self.target.currentText().strip() or None) if self.target_box.isEnabled() else None,
            "conditions": self.conditions.text().strip(),
            "notes": self.notes.text().strip(),
            "update_measured": self.update_measured.isChecked(),
        }


def ask(snap, parent=None, instrument=None):
    """Show the dialog; returns the choices dict, or None when cancelled."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])   # noqa: F841
    dlg = SaveDialog(snap, parent, instrument)
    if dlg.exec_() != QtWidgets.QDialog.Accepted:
        return None
    ch = dlg.choices()
    R.remember_choices(ch)          # new options are kept even if the recording itself fails
    return ch


def ask_and_record(snap, parent=None, instrument=None):
    """Dialog + vna_record.record; shows the result in a message box. Returns the record result or None."""
    ch = ask(snap, parent, instrument)
    if ch is None:
        return None
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
    try:
        res = R.record(snap, ch)
    except Exception as e:
        QtWidgets.QApplication.restoreOverrideCursor()
        QtWidgets.QMessageBox.critical(parent, "Save failed", repr(e))
        return None
    QtWidgets.QApplication.restoreOverrideCursor()
    if res["ok"]:
        QtWidgets.QMessageBox.information(parent, "Saved", "RID %d\n%s\n\ninstrument: %s" % (
            res["rid"], res["data_dir"], os.path.basename(R.component_path(ch["instrument"]))))
    else:
        QtWidgets.QMessageBox.warning(parent, "Saved, not recorded", res["message"])
    return res
