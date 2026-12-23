
"""Run everything with one command: python main.py"""

import numpy as np  # Imports NumPy for working with numerical data and arrays.

from simulator import simulate  # Imports the function that generates simulated sensor data.

from preprocessing import FS, align_accelerometer, fill_gaps  # Imports sampling frequency, sensor alignment, and missing-data handling functions.

from motion_removal import clean_window, step_rate_from_acc  # Imports the function that removes movement-related noise from the PPG signal.

from heart_rate import estimate_hr  # Imports the function that calculates heart rate (BPM) and confidence.

from quality_check import bad_samples, is_no_data, quality_flag  # Imports functions that identify bad samples, check missing data, and judge signal quality.

from evaluation import (print_report, save_plots, save_q2_fix_comparison, print_second_table, save_csv,
                        print_bad_sensor_report, print_worst_error_report)  # Imports reporting and plotting functions.


WINDOW_S = 8  # Sets the processing window to 8 seconds. Each calculation uses 8 seconds of PPG data.


def run_pipeline(ppg, acc, ambient, step_rate=None, window_s=None):  # Defines the main function that processes sensor data and estimates heart rate.
    """One heart rate and quality flag for every second."""

    acc = align_accelerometer(acc, len(ppg))  # Aligns accelerometer data with PPG data so both have matching lengths.

    window_s = WINDOW_S if window_s is None else window_s  # Uses 8 seconds by default, unless a different window duration is provided.

    bad = bad_samples(ppg)  # Identifies bad or unreliable samples in the original PPG signal.

    n = len(ppg) // FS  # Calculates the total number of complete seconds in the PPG recording.

    hr, flags = np.full(n, np.nan), np.full(n, "no data", dtype=object)  # Creates two arrays: one for heart rates (initially NaN) and another for quality labels (initially no data).

    previous, untrusted = None, 0  # Previous stores the last trusted heart rate; untrusted counts consecutive seconds with results that are not good.

    for sec in range(window_s, n):  # Starts processing from second 8 and moves forward by 1 second each time.

        s = slice((sec - window_s) * FS, sec * FS)  # Selects the latest 8 seconds of data by calculating the starting and ending sample positions.

        if not is_no_data(bad[s]):  # Checks whether the selected 8-second window contains usable PPG data.

            cleaned = clean_window(fill_gaps(ppg[s], bad[s]), acc[s], ambient[s])  # Fills bad PPG samples and then removes motion-related noise using accelerometer and ambient-light data.

            hr[sec], confidence = estimate_hr(cleaned, previous)  # Estimates heart rate in BPM and calculates confidence using the cleaned signal and previous trusted estimate.

            cadence = None if step_rate is None else float(step_rate[(sec - 1) * FS:sec * FS].mean())  # If step-rate data exists, calculates its average for the latest 1 second; otherwise, keeps cadence as None.

            flags[sec] = quality_flag(bad[s], confidence, hr[sec], previous, cadence)  # Checks the signal quality using bad samples, confidence, current HR, previous HR, and cadence; stores the quality label.

        if flags[sec] == "good":  # Checks whether the current heart-rate estimate has good quality.

            previous, untrusted = hr[sec], 0  # Saves the current HR as the previous trusted value and resets the untrusted counter to zero.

        else:  # Runs when the current quality flag is not good (degraded or no data).

            untrusted += 1  # Increases the counter by one for each consecutive untrusted second.

            if untrusted > 10:  # Checks whether more than 10 consecutive seconds have been untrusted.

                previous = None  # Resets the previous trusted HR because the older estimate may no longer be reliable.

    return hr, flags  # Returns the heart-rate array and corresponding quality flags.


if __name__ == "__main__":
    from pathlib import Path
    import motion_removal

    data = simulate(seed=1)
    step_rate = step_rate_from_acc(align_accelerometer(data["acc"], len(data["ppg"])))

    # Q2: compare original and revised motion subtraction on the same recording.
    motion_removal.MOTION_SUBTRACTION = 1.0
    original_hr, _ = run_pipeline(data["ppg"], data["acc"], data["ambient"], step_rate)
    motion_removal.MOTION_SUBTRACTION = 0.5
    hr, flags = run_pipeline(data["ppg"], data["acc"], data["ambient"], step_rate)
    save_q2_fix_comparison(data, original_hr, hr)

    # Compact report: only the metrics needed to compare the pipeline.
    truth = data["true_hr"][np.arange(len(hr)) * FS]
    valid = np.isfinite(hr)
    mae = np.mean(np.abs(hr[valid] - truth[valid])) if valid.any() else float("nan")
    print("\nFINAL PIPELINE — Q2 FIX HELD CONSTANT FOR Q3/Q4")
    print(f"Motion subtraction: {motion_removal.MOTION_SUBTRACTION:.1f} (50%)")
    print(f"Cadence overlap tolerance: {__import__('quality_check').CADENCE_OVERLAP_BPM:.1f} BPM")
    print(f"MAE: {mae:.2f} BPM")
    for label in ("good", "degraded", "no data"):
        print(f"{label.title():9s}: {100*np.mean(flags == label):5.1f}%")

    data["measured_step_rate"] = step_rate
    save_plots(data, hr, flags)
    save_csv(hr, flags)
    # The requested compact package omits the separate flat-line/saturation diagnostic plot.
    bad_plot = Path(__file__).parent / "results" / "bad_sensor_detection.png"
    if bad_plot.exists():
        bad_plot.unlink()
