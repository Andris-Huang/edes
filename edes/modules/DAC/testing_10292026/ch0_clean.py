"""Flag load glitches in the ch0 readings (seen at VDD 1.5 V: the register jumps to the word
shifted by 1-3 bits, sometimes partway through the reads of one code with no load sent).
A glitch is >100 LSB off, the real INL/DNL are tens of LSB at most, the noise 0.5 LSB."""
import warnings
import numpy as np

COARSE_TOL = 200      # LSB from the robust best-fit line of the coarse sweep
READ_TOL = 10         # LSB from the median of the reads at the same code


def coarse_mask(codes, raw, lsb):
    """True for good reads of the coarse sweep (raw: codes x reads)."""
    good = np.ones(raw.shape, bool)
    for _ in range(3):
        keep = good.all(1)
        fit = np.polyfit(codes[keep], np.median(raw[keep], 1), 1)
        good = np.abs(raw - np.polyval(fit, codes)[:, None]) < COARSE_TOL * lsb
    return good & read_mask(raw, lsb)


def read_mask(raw, lsb):
    """True for reads within READ_TOL LSB of the median at their code (last axis = reads)."""
    return np.abs(raw - np.median(raw, -1, keepdims=True)) < READ_TOL * lsb


def masked_stats(raw, good):
    """Mean and std over the good reads of each code (NaN where none is good)."""
    r = np.where(good, raw, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(r, -1), np.nanstd(r, -1)
