"""Find the heart rate as the strongest rhythm in a cleaned window."""
import numpy as np
from preprocessing import FS, BAND

def estimate_hr(x, previous=None):
    """Return (bpm, confidence)."""
    nfft = 8192
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / FS)
    in_band = (f >= BAND[0]) & (f <= BAND[1])
    score = np.where(in_band, power, 0)
    if previous is not None:   # heart rate cannot jump far in one second
        score = score * np.exp(-0.5 * ((f * 60 - previous) / 25) ** 2)
    peak = f[np.argmax(score)]
    confidence = power[np.abs(f - peak) <= 0.15].sum() / (power[in_band].sum() + 1e-12)
    return peak * 60, confidence
