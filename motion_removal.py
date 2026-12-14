"""Subtract whatever the light and motion sensors can explain."""
import numpy as np
from preprocessing import bandpass

def remove_reference(signal, refs):
    """Least squares: find the mix of reference signals that best matches
    `signal`, then subtract it."""
    weights, *_ = np.linalg.lstsq(refs, signal, rcond=None)
    return signal - refs @ weights

def clean_window(ppg, acc, ambient):
    y = bandpass(ppg)
    y = remove_reference(y, bandpass(ambient)[:, None])
    a = bandpass(acc)
    delayed = np.hstack([np.roll(a, k, axis=0) for k in (0, 4, 8, 12)])
    return remove_reference(y, delayed)
