"""Run everything with one command: python main.py"""
import numpy as np
from simulator import simulate
from preprocessing import FS, align_accelerometer, fill_gaps
from motion_removal import clean_window
from heart_rate import estimate_hr
from quality_check import bad_samples, is_no_data, quality_flag
from evaluation import print_report, save_plots

WINDOW_S = 8

def run_pipeline(ppg, acc, ambient):
    """One heart rate and quality flag for every second."""
    acc = align_accelerometer(acc, len(ppg))
    bad = bad_samples(ppg)
    n = len(ppg) // FS
    hr, flags = np.full(n, np.nan), np.full(n, "no data", dtype=object)
    previous, untrusted = None, 0
    for sec in range(WINDOW_S, n):
        s = slice((sec - WINDOW_S) * FS, sec * FS)
        if not is_no_data(bad[s]):
            cleaned = clean_window(fill_gaps(ppg[s], bad[s]), acc[s], ambient[s])
            hr[sec], confidence = estimate_hr(cleaned, previous)
            flags[sec] = quality_flag(bad[s], confidence, hr[sec], previous)
        if flags[sec] == "good":
            previous, untrusted = hr[sec], 0
        else:
            untrusted += 1
            if untrusted > 10:
                previous = None          # the old value is stale
    return hr, flags

if __name__ == "__main__":
    data = simulate(seed=1)
    hr, flags = run_pipeline(data["ppg"], data["acc"], data["ambient"])
    print_report(data, hr, flags)
    save_plots(data, hr, flags)
