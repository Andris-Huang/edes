"""2026-11-20: DAC supplies back on the Rigol DP822A (CH1 -> VDD09, CH2 -> VDD18), Keithley 2100 in series with VDD18.

Writes safe limits (outputs off), CH1 0.9 V on, CH2 1.0 V on (only with CH1 >= 0.85 V), ramps CH2 to 1.8 V.
Aborts (CH2 off, then CH1 off) on CC mode (UR is allowed), OVP/OCP trip, I(VDD18) >= 4.5 mA or CH1 < 0.85 V.
Leaves both supplies on at the end. Log -> /home/electron/data/DAC_11202026/dp822_check.log
"""
import os, sys, time
import numpy as np
import pyvisa

OUT = "/home/electron/data/DAC_11202026"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "dp822_check.log"), "a")

V09, V18_START = 0.9, 1.0
V18 = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8     # final VDD18 setpoint (python dp822_check.py 1.5)
assert V18_START <= V18 <= 1.8
CC, OCP = 0.005, 0.010
OVP = {"CH1": 1.0, "CH2": 1.9}
I18_MAX = 0.0045


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


rm = pyvisa.ResourceManager()
p = rm.open_resource("USB0::6833::3601::DP8L251900013::0::INSTR"); p.timeout = 5000
k = rm.open_resource("USB0::1510::8448::1243106::0::INSTR"); k.timeout = 8000
q = lambda c: p.query(c).strip()


def all_off(why):
    p.write(":OUTP CH2,OFF"); time.sleep(0.2); p.write(":OUTP CH1,OFF")
    log("ABORT:", why, "| outputs", q(":OUTP? CH1"), q(":OUTP? CH2"))
    sys.exit(1)


def meas(ch):
    v, i, _ = (float(x) for x in q(f":MEAS:ALL? {ch}").split(","))
    return v, i, q(f":OUTP:MODE? {ch}")


def tripped(ch):
    return q(f":OUTP:OVP:QUES? {ch}") == "YES" or q(f":OUTP:OCP:QUES? {ch}") == "YES"


def i18():
    return float(k.query(":READ?"))


# ---- 1. safe limits, outputs off ----
for ch in ("CH1", "CH2"):
    if q(f":OUTP? {ch}") != "OFF":
        all_off(f"{ch} was already on")
for ch, v in (("CH1", V09), ("CH2", V18_START)):
    p.write(f":APPL {ch},{v},{CC}")
    p.write(f":OUTP:OVP:VAL {ch},{OVP[ch]}"); p.write(f":OUTP:OVP {ch},ON")
    p.write(f":OUTP:OCP:VAL {ch},{OCP}"); p.write(f":OUTP:OCP {ch},ON")
    p.write(f":OUTP:OVP:CLEAR {ch}"); p.write(f":OUTP:OCP:CLEAR {ch}")
time.sleep(0.3)
for ch, v in (("CH1", V09), ("CH2", V18_START)):
    appl = q(f":APPL? {ch}").split(",")
    ovp, ocp = float(q(f":OUTP:OVP:VAL? {ch}")), float(q(f":OUTP:OCP:VAL? {ch}"))
    log(ch, "APPL", appl[1:], "OVP", q(f":OUTP:OVP? {ch}"), ovp, "OCP", q(f":OUTP:OCP? {ch}"), ocp)
    if (abs(float(appl[1]) - v) > 1e-3 or float(appl[2]) > CC + 1e-4 or ovp > OVP[ch] + 1e-3 or ocp > OCP + 1e-4
            or q(f":OUTP:OVP? {ch}") != "ON" or q(f":OUTP:OCP? {ch}") != "ON"):
        all_off(f"{ch} limits did not read back correctly")

# ---- 2. Keithley 2100: DC current, fixed 10 mA range, single reading ----
k.write(":CONF:CURR:DC 0.01"); k.write(":CURR:DC:NPLC 1"); k.write(":SAMP:COUN 1"); k.write(":TRIG:COUN 1")
k.write(":TRIG:SOUR IMM")
log("K2100", k.query(":FUNC?").strip(), "range", k.query(":CURR:DC:RANG?").strip(), "I0 =", f"{i18()*1e6:.2f} uA")

# ---- 3. CH1 (VDD09) on ----
for attempt in range(2):
    p.write(":OUTP CH1,ON"); time.sleep(1.0)
    v1, i1, m1 = meas("CH1")
    log(f"CH1 on (try {attempt+1}): {v1:.3f} V {i1*1e3:.1f} mA {m1}")
    if v1 >= 0.85 and m1 == "CV" and not tripped("CH1"):
        break
    p.write(":OUTP CH1,OFF"); p.write(":OUTP:OCP:CLEAR CH1"); p.write(":OUTP:OVP:CLEAR CH1"); time.sleep(0.5)
else:
    all_off("CH1 did not come up in CV at >= 0.85 V (short on VDD09?)")

# ---- 4. CH2 (VDD18) on at 1.0 V, ramp to 1.8 V ----
for attempt in range(2):          # 11-24: CH2 OCP tripped once at turn-on (inrush), like CH1 -> one retry
    p.write(":OUTP CH2,ON"); time.sleep(1.0)
    v1, i1, m1 = meas("CH1"); v2, i2, m2 = meas("CH2")
    log(f"CH2 on (try {attempt+1}): {v2:.3f} V {i2*1e3:.1f} mA {m2} | CH1 {v1:.3f} V {m1}")
    if v2 >= 0.9 and m2 != "CC" and not tripped("CH2") and v1 >= 0.85:
        break
    p.write(":OUTP CH2,OFF"); p.write(":OUTP:OCP:CLEAR CH2"); p.write(":OUTP:OVP:CLEAR CH2"); time.sleep(0.5)
else:
    all_off("CH2 did not come up at 1.0 V (short on VDD18?)")
rows = []
for v in np.round(np.arange(V18_START, V18 + 1e-9, 0.1), 3):
    p.write(f":SOUR2:VOLT {v}"); time.sleep(0.6)
    v1, i1, m1 = meas("CH1"); v2, i2, m2 = meas("CH2"); ik = i18()
    rows.append((v, v1, i1, v2, i2, ik))
    log(f"set {v:.2f} V | CH1 {v1:.3f} V {i1*1e3:.1f} mA {m1} | CH2 {v2:.3f} V {i2*1e3:.1f} mA {m2} | "
        f"K2100 I(VDD18) = {ik*1e6:.2f} uA")
    if "CC" in (m1, m2) or tripped("CH1") or tripped("CH2"):   # UR allowed (user 11-20: CH2 flags UR at ~1 mA load)
        all_off("a channel in CC / tripped")
    if v1 < 0.85:
        all_off("CH1 collapsed below 0.85 V")
    if abs(ik) >= I18_MAX:
        all_off(f"I(VDD18) {ik*1e3:.2f} mA >= {I18_MAX*1e3} mA")

np.savetxt(os.path.join(OUT, "dp822_check_ramp.csv"), rows, delimiter=",",
           header="V18_set,V1_meas,I1_meas,V2_meas,I2_meas,I18_keithley_A")
log(f"DONE: both supplies left ON (CH1 0.9 V, CH2 {V18} V)")
