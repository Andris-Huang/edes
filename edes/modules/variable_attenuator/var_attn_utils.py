import numpy as np

# ZX73-2500+ datasheet (Mini-Circuits rev. D), "Typical attenuation at 1000 MHz",
# digitized from the plotted curves. Attenuation in dB (insertion loss included)
# vs control voltage, for the two supply voltages V+ (the gaps in the dashed
# V+ = 5 V trace at 4.5/5.5/7.5/15/17 V are interpolated).
# Note: get_vctrl's table below (measured in the lab at 1.474 GHz) tracks the
# V+ = 5 V curve, so it does not apply with the attenuator powered at 3 V.
ZX73_VCTRL = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5,
                       7.0, 7.5, 8.0, 9.0, 10.0, 12.0, 15.0, 17.0])
ZX73_ATTN_DB = {
    3: np.array([23.0, 16.8, 13.75, 11.56, 9.84, 8.76, 7.71, 6.91, 6.11, 5.45, 5.0,
                 4.70, 4.51, 4.42, 4.09, 3.92, 3.55, 3.38, 3.20]),
    5: np.array([33.9, 23.0, 18.8, 15.7, 13.35, 12.38, 11.4, 10.5, 9.7, 8.91, 8.22,
                 7.64, 7.05, 6.51, 5.24, 4.61, 3.88, 3.5, 3.3]),
}

# The attenuator in the trap-RF chain is powered at V+ = 5 V (in-situ calibration
# 2026-10-23 follows the 5 V curve, not the 3 V one), so 5 V is the default below.
ZX73_V_SUPPLY = 5

# In-situ ZX73 curve, va_calibration.py 2026-10-23 17:14 (V+ = 5 V, 1462.4 MHz,
# Valon -15 and -10 dBm averaged, the two agree within 0.3 dB):
# /home/electron/data/RFSoc_data/va_cal/va_cal_20261023_171454.json
# RELATIVE power [dB] at the RFSoC pickoff vs Vctrl = 10 V. It does not give the
# absolute insertion loss; at 10 V that is ~4.6 dB (datasheet V+ = 5 V, and the
# lab table in get_vctrl extrapolates to ~4.5 dB at 1.474 GHz).
ZX73_INSITU_VCTRL = np.array([10.0, 9.5, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0,
                              4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5])
ZX73_INSITU_REL_DB = np.array([0.00, -0.27, -0.74, -1.56, -1.86, -2.19, -2.66, -3.52,
                               -4.00, -4.48, -5.10, -6.19, -7.14, -8.23, -9.76, -12.52,
                               -17.25, -27.19])


def zx73_attn_db(vctrl, v_supply=ZX73_V_SUPPLY):
    """Datasheet attenuation [dB] of the ZX73-2500+ at control voltage(s) vctrl."""
    return np.interp(vctrl, ZX73_VCTRL, ZX73_ATTN_DB[v_supply])


def zx73_rel_db_measured(vctrl):
    """In-situ power change [dB] relative to Vctrl = 10 V (2026-10-23 calibration)."""
    return np.interp(vctrl, ZX73_INSITU_VCTRL[::-1], ZX73_INSITU_REL_DB[::-1])


def zx73_vctrl_measured(rel_db):
    """Vctrl [V] for a power change rel_db [dB, <= 0] relative to Vctrl = 10 V
    (inverse of zx73_rel_db_measured)."""
    r = ZX73_INSITU_REL_DB
    if np.any(np.asarray(rel_db) > r[0]) or np.any(np.asarray(rel_db) < r[-1]):
        raise ValueError(f"{rel_db} dB outside the measured range {r[-1]:.1f}..{r[0]:.1f} dB")
    return np.interp(rel_db, r[::-1], ZX73_INSITU_VCTRL[::-1])


def zx73_vctrl(attn_db, v_supply=ZX73_V_SUPPLY):
    """Control voltage [V] for a datasheet attenuation attn_db (inverse of
    zx73_attn_db; attenuation falls monotonically with Vctrl)."""
    a = ZX73_ATTN_DB[v_supply]
    if np.any(np.asarray(attn_db) < a[-1]) or np.any(np.asarray(attn_db) > a[0]):
        raise ValueError(f"attenuation {attn_db} dB outside the datasheet range "
                         f"{a[-1]:.1f}..{a[0]:.1f} dB (V+ = {v_supply} V)")
    return np.interp(attn_db, a[::-1], ZX73_VCTRL[::-1])


def get_vctrl(p_out_desired_dbm, P_in=5.0):
    """
    Translates a desired output power to the required control voltage.
    Assumes a constant input power of 5 dBm.
    """
    # P_IN = 5.0 # dBm
    
    # Required S21 to achieve the desired output power
    s21_required = p_out_desired_dbm - P_in
    
    # Data extracted from the S21 vs Vctrl plot
    # Arrays must be monotonically increasing for numpy.interp to work properly on the x-axis
    s21_data = np.array([-40.5, -31.0, -21.0, -17.0, -15.0, -13.2, -12.0, -11.0, 
                         -10.0, -9.5, -8.8, -8.2, -7.6, -7.0, -6.4, -5.8, -5.2, -4.8])
    
    vctrl_data = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 
                           5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5])
    
    # Check if the requested power is physically possible with this attenuator
    if s21_required < s21_data[0]:
        raise ValueError(f"Desired P_out is too low. Minimum achievable S21 is {s21_data[0]} dB.")
    if s21_required > s21_data[-1]:
        raise ValueError(f"Desired P_out is too high. Maximum achievable S21 is {s21_data[-1]} dB.")
        
    # Interpolate to find the exact Vctrl
    vctrl_target = np.interp(s21_required, s21_data, vctrl_data)
    
    return vctrl_target