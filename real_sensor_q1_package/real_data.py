"""Compare real-data quality flags with and without accelerometer-derived cadence.

Run from this folder:
    python real_data.py

Place the paired DATA_*.mat and DATA_*_BPMtrace.mat files in Training_data/.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from heart_rate import estimate_hr
from quality_check import bad_samples, is_no_data, quality_flag
from motion_removal import clean_window
from preprocessing import fill_gaps
from preprocessing import FS, align_accelerometer
from motion_removal import step_rate_from_acc

FOLDER = Path(__file__).parent / "Training_data"


def load_recording(path):
    """Load PPG and 3-axis accelerometer; convert 125 Hz to pipeline rates."""
    sig = loadmat(path)["sig"]
    ppg = sig[-5].astype(float)
    acc = sig[-3:].T.astype(float)
    ppg = (ppg - np.median(ppg)) / (np.std(ppg) + 1e-12)
    ppg = resample_poly(ppg, 4, 5)          # PPG: 125 -> 100 Hz
    acc = resample_poly(acc, 2, 5, axis=0)  # accelerometer: 125 -> 50 Hz
    return ppg, acc


def load_reference(path):
    """Return reference BPM trace if present; otherwise None."""
    ref_path = path.with_name(path.stem + "_BPMtrace.mat")
    if not ref_path.exists():
        return None
    return np.asarray(loadmat(ref_path)["BPM0"]).ravel()




def compare_flags_once(ppg, acc, ambient, cadence, window_s=8):
    """Compute both flag streams while cleaning each PPG window only once."""
    ppg = np.asarray(ppg, dtype=float)
    acc = align_accelerometer(np.asarray(acc, dtype=float), len(ppg))
    bad = bad_samples(ppg)
    n = len(ppg) // FS
    hr = np.full(n, np.nan)
    before = np.full(n, "no data", dtype=object)
    after = np.full(n, "no data", dtype=object)
    prev_before = prev_after = None
    untrusted_before = untrusted_after = 0

    for sec in range(window_s, n):
        window = slice((sec - window_s) * FS, sec * FS)
        if not is_no_data(bad[window]):
            cleaned = clean_window(fill_gaps(ppg[window], bad[window]),
                                   acc[window], ambient[window])
            bpm_b, conf_b = estimate_hr(cleaned, prev_before)
            bpm_a, conf_a = estimate_hr(cleaned, prev_after)
            hr[sec] = bpm_a
            before[sec] = quality_flag(bad[window], conf_b, bpm_b, prev_before, None)

            cadence_values = np.asarray(cadence[(sec - 1) * FS:sec * FS], dtype=float)
            finite = cadence_values[np.isfinite(cadence_values)]
            current_cadence = float(np.mean(finite)) if finite.size else None
            after[sec] = quality_flag(bad[window], conf_a, bpm_a, prev_after, current_cadence)

        if before[sec] == "good":
            prev_before, untrusted_before = bpm_b, 0
        else:
            untrusted_before += 1
            if untrusted_before > 10:
                prev_before = None

        if after[sec] == "good":
            prev_after, untrusted_after = bpm_a, 0
        else:
            untrusted_after += 1
            if untrusted_after > 10:
                prev_after = None
    return hr, before, after


def main():
    files = sorted(p for p in FOLDER.glob("DATA_*.mat") if "BPMtrace" not in p.name)
    if not files:
        raise SystemExit(f"No DATA recordings found in {FOLDER}")

    rows = []
    total_changed = total_good_to_degraded = 0
    print("REAL SENSOR DATA: QUALITY FLAGS BEFORE AND AFTER STEP-RATE RULE")
    print("Before: no step rate supplied. After: measured accelerometer step rate.\n")
    print(f"{'Recording':18} {'Good before':>12} {'Good after':>11} {'Changed':>8} {'Good->degraded':>15} {'MAE BPM':>9}")

    for path in files:
        ppg, acc = load_recording(path)
        ambient = np.zeros(len(ppg), dtype=float)  # no ambient-light channel in this dataset
        aligned_acc = align_accelerometer(acc, len(ppg))
        cadence = step_rate_from_acc(aligned_acc)

        hr_after, flags_before, flags_after = compare_flags_once(
            ppg, acc, ambient, cadence
        )
        hr_before = hr_after

        changed_idx = np.flatnonzero(flags_before != flags_after)
        gd_idx = np.flatnonzero((flags_before == "good") & (flags_after == "degraded"))
        total_changed += len(changed_idx)
        total_good_to_degraded += len(gd_idx)

        ref = load_reference(path)
        mae_text = "n/a"
        if ref is not None:
            # Each BPM reference corresponds to an 8-second window, updated every 2 seconds.
            ref_sec = 8 + 2 * np.arange(len(ref))
            keep = ref_sec < len(hr_before)
            ref_sec, ref = ref_sec[keep], ref[keep]
            valid = np.isfinite(hr_before[ref_sec]) & np.isfinite(ref)
            if np.any(valid):
                mae_text = f"{np.mean(np.abs(hr_before[ref_sec][valid] - ref[valid])):.1f}"

        print(f"{path.stem:18} {np.sum(flags_before == 'good'):12d} "
              f"{np.sum(flags_after == 'good'):11d} {len(changed_idx):8d} "
              f"{len(gd_idx):15d} {mae_text:>9}")

        for sec in gd_idx:
            cv = cadence[max(0, (sec - 1) * FS):sec * FS]
            cv = cv[np.isfinite(cv)]
            step = float(np.mean(cv)) if cv.size else float("nan")
            difference = abs(float(hr_after[sec]) - step) if np.isfinite(step) else float("nan")
            print(f"  second {sec}: good -> degraded; HR={hr_after[sec]:.1f} BPM, "
                  f"step rate={step:.1f} BPM, difference={difference:.1f} BPM")

        rows.append({
            "recording": path.stem,
            "good_before": int(np.sum(flags_before == "good")),
            "good_after": int(np.sum(flags_after == "good")),
            "changed_seconds": int(len(changed_idx)),
            "good_to_degraded_seconds": int(len(gd_idx)),
            "changed_second_indices": ";".join(map(str, changed_idx.tolist())),
            "good_to_degraded_indices": ";".join(map(str, gd_idx.tolist())),
            "reference_mae_bpm": mae_text,
        })

    out = Path(__file__).parent / "real_data_q1_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSUMMARY")
    print(f"Recordings processed: {len(files)}")
    print(f"All changed flags: {total_changed}")
    print(f"Good -> degraded changes: {total_good_to_degraded}")
    print(f"Detailed results saved to: {out.name}")


if __name__ == "__main__":
    main()
