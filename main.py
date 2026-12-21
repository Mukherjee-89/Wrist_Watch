
"""Run everything with one command: python main.py"""
import numpy as np
from simulator import simulate
from preprocessing import FS, align_accelerometer, fill_gaps
from motion_removal import clean_window
from heart_rate import estimate_hr
from quality_check import bad_samples, is_no_data, quality_flag
from evaluation import (print_report, save_plots, print_second_table, save_csv,
                        print_bad_sensor_report)

WINDOW_S = 8

def run_pipeline(ppg, acc, ambient, step_rate=None, window_s=None):
    """One heart rate and quality flag for every second."""
    acc = align_accelerometer(acc, len(ppg))
    window_s = WINDOW_S if window_s is None else window_s
    bad = bad_samples(ppg)
    n = len(ppg) // FS
    hr, flags = np.full(n, np.nan), np.full(n, "no data", dtype=object)
    previous, untrusted = None, 0
    for sec in range(window_s, n):
        s = slice((sec - window_s) * FS, sec * FS)
        if not is_no_data(bad[s]):
            cleaned = clean_window(fill_gaps(ppg[s], bad[s]), acc[s], ambient[s])
            hr[sec], confidence = estimate_hr(cleaned, previous)
            cadence = None if step_rate is None else float(step_rate[(sec - 1) * FS:sec * FS].mean())
            flags[sec] = quality_flag(bad[s], confidence, hr[sec], previous, cadence)
        if flags[sec] == "good":
            previous, untrusted = hr[sec], 0
        else:
            untrusted += 1
            if untrusted > 10:
                previous = None          # the old value is stale
    return hr, flags

if __name__ == "__main__":
    data = simulate(seed=1)
    hr, flags = run_pipeline(data["ppg"], data["acc"], data["ambient"], data["step_rate"])
    print_report(data, hr, flags)
    print_second_table(hr, flags)
    print_bad_sensor_report(data)
    save_csv(hr, flags)
    save_plots(data, hr, flags)
