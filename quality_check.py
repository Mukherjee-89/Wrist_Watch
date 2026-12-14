"""Spot bad samples and decide how far to trust each estimate."""
import numpy as np
from preprocessing import FS

SATURATION = 20.0        # sensor rail, in simulator units
MIN_CONFIDENCE = 0.45

def bad_samples(ppg):
    """True where the signal is stuck at the rail or flat (contact lost)."""
    bad = np.abs(ppg) >= SATURATION
    n = FS // 2
    for i in range(0, len(ppg), n):
        if np.ptp(ppg[i:i + n]) < 0.02:
            bad[i:i + n] = True
    return bad

def is_no_data(bad):
    return bad.mean() > 0.4 or bad[-2 * FS:].all()

def quality_flag(bad, confidence, bpm, previous):
    jumped = previous is not None and abs(bpm - previous) > 10
    if bad.mean() < 0.1 and confidence >= MIN_CONFIDENCE and not jumped:
        return "good"
    return "degraded"
