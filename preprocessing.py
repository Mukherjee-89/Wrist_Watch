
"""Spot bad samples and decide how far to trust each estimate."""
import numpy as np
from preprocessing import FS

SATURATION = 20.0        # sensor rail, in simulator units
MIN_CONFIDENCE = 0.45

# why a sample is bad
OK, FLAT, SATURATED, MISSING = 0, 1, 2, 3
REASONS = {FLAT: "flat-line (possible contact loss)",
           SATURATED: "saturated (sensor at its limit)",
           MISSING: "missing readings (invalid data)"}

def bad_reasons(ppg):
    """Label every sample: OK, FLAT, SATURATED or MISSING (later labels win)."""
    reason = np.full(len(ppg), OK, dtype=int)
    n = FS // 2                                    # look at half-second blocks
    for i in range(0, len(ppg), n):
        if np.ptp(ppg[i:i + n]) < 0.02:            # a living pulse always moves
            reason[i:i + n] = FLAT
    reason[np.abs(np.nan_to_num(ppg)) >= SATURATION] = SATURATED
    reason[np.isnan(ppg)] = MISSING
    return reason

def bad_samples(ppg):
    """True where the signal is flat, stuck at the rail or missing."""
    return bad_reasons(ppg) != OK

def bad_segments(ppg):
    """List of (reason, start_s, end_s) for each run of the same bad reason."""
    reason, segments, start = bad_reasons(ppg), [], 0
    for i in range(1, len(reason) + 1):
        if i == len(reason) or reason[i] != reason[start]:
            if reason[start] != OK:
                segments.append((int(reason[start]), start / FS, i / FS))
            start = i
    return segments

def is_no_data(bad):
    return bad.mean() > 0.4 or bad[-2 * FS:].all()

def quality_flag(bad, confidence, bpm, previous, step_rate=None):
    jumped = previous is not None and abs(bpm - previous) > 10
    cadence_overlap = step_rate is not None and abs(bpm - step_rate) <= 5
    if bad.mean() < 0.1 and confidence >= MIN_CONFIDENCE and not jumped and not cadence_overlap:
        return "good"
    return "degraded"
