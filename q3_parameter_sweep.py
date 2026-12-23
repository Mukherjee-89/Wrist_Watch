"""Question 3: one-at-a-time parameter sensitivity sweep over seeds 0-4."""
from pathlib import Path
import csv
import numpy as np
import preprocessing, heart_rate, quality_check, motion_removal
from simulator import simulate
from preprocessing import FS, align_accelerometer
from main import run_pipeline

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

# The assignment explicitly defines these parameter groups and values.
BASE = {
    "window_s": 8,
    "band": (0.7, 3.5),
    "flat_threshold": 0.02,
    "no_data_fraction": 0.4,
    "min_confidence": 0.45,
    "cadence_tolerance": 5.0,
    "saturation": 20.0,
}

CASES = [
    ("Baseline", "baseline", None),
    ("Window", "4 s (half)", {"window_s": 4}),
    ("Window", "16 s (double)", {"window_s": 16}),
    ("Filter band", "0.35-1.75 Hz (half)", {"band": (0.35, 1.75)}),
    ("Filter band", "1.4-7.0 Hz (double)", {"band": (1.4, 7.0)}),
    ("Flat-line threshold", "0.01 (half)", {"flat_threshold": 0.01}),
    ("Flat-line threshold", "0.04 (double)", {"flat_threshold": 0.04}),
    ("SATURATION", "10 (half)", {"saturation": 10.0}),
    ("SATURATION", "40 (double)", {"saturation": 40.0}),
    ("No-data fraction", "0.2 (half)", {"no_data_fraction": 0.2}),
    ("No-data fraction", "0.8 (double)", {"no_data_fraction": 0.8}),
    ("No-data fraction", "0.04 (10x lower)", {"no_data_fraction": 0.04}),
    ("No-data fraction", "4.0 (10x higher)", {"no_data_fraction": 4.0}),
    ("MIN_CONFIDENCE", "0.225 (half)", {"min_confidence": 0.225}),
    ("MIN_CONFIDENCE", "0.9 (double)", {"min_confidence": 0.9}),
    ("MIN_CONFIDENCE", "0.045 (10x lower)", {"min_confidence": 0.045}),
    ("MIN_CONFIDENCE", "4.5 (10x higher)", {"min_confidence": 4.5}),
    ("Cadence tolerance", "2.5 BPM (half)", {"cadence_tolerance": 2.5}),
    ("Cadence tolerance", "10 BPM (double)", {"cadence_tolerance": 10.0}),
    ("Cadence tolerance", "0.5 BPM (10x lower)", {"cadence_tolerance": 0.5}),
    ("Cadence tolerance", "50 BPM (10x higher)", {"cadence_tolerance": 50.0}),
]


def configure(changes):
    c = BASE.copy()
    if changes:
        c.update(changes)
    # Reset every tunable setting for each run; only one is changed per case.
    quality_check.FLAT_THRESHOLD = c["flat_threshold"]
    quality_check.NO_DATA_FRACTION = c["no_data_fraction"]
    quality_check.MIN_CONFIDENCE = c["min_confidence"]
    quality_check.CADENCE_OVERLAP_BPM = c["cadence_tolerance"]
    quality_check.SATURATION = c["saturation"]
    preprocessing.BAND = c["band"]
    heart_rate.BAND = c["band"]  # heart_rate imported BAND directly, so update both modules.
    motion_removal.MOTION_SUBTRACTION = 0.5  # Hold the Q2 fix constant throughout Q3.
    return c


def run_one(seed, changes):
    cfg = configure(changes)
    data = simulate(seed=seed)
    acc = align_accelerometer(data["acc"], len(data["ppg"]))
    cadence = motion_removal.step_rate_from_acc(acc, window_s=8)
    hr, flags = run_pipeline(data["ppg"], data["acc"], data["ambient"], cadence,
                             window_s=cfg["window_s"])
    truth = data["true_hr"][np.arange(len(hr)) * FS]
    valid = np.isfinite(hr)
    mae = float(np.mean(np.abs(hr[valid] - truth[valid]))) if valid.any() else float("nan")
    n = len(flags)
    return {
        "seed": seed, "mae": mae,
        "good_pct": 100 * np.mean(flags == "good"),
        "degraded_pct": 100 * np.mean(flags == "degraded"),
        "no_data_pct": 100 * np.mean(flags == "no data"),
        "numeric_pct": 100 * np.mean(valid),
    }

from concurrent.futures import ProcessPoolExecutor
import os
SEED_COUNT = int(os.environ.get("Q3_SEED_COUNT", "5"))
CHUNK = os.environ.get("Q3_CHUNK")
if CHUNK is not None:
    CHUNK = int(CHUNK)
    CASES = CASES[CHUNK*5:(CHUNK+1)*5]

def worker(seed):
    out = []
    for parameter, label, changes in CASES:
        r = run_one(seed, changes)
        r.update(parameter=parameter, setting=label)
        out.append(r)
    return out

def main():
    # Windows starts worker processes by importing this file again.
    # Keeping pool creation inside this guarded main() prevents recursive spawning.
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1)) as pool:
        per_seed = list(pool.map(worker, range(SEED_COUNT)))

    rows = [r for group in per_seed for r in group]
    rows.sort(key=lambda r: (next(i for i, c in enumerate(CASES)
                                  if c[0] == r["parameter"] and c[1] == r["setting"]), r["seed"]))
    per_seed_name = "q3_parameter_sweep_per_seed.csv" if CHUNK is None else f"q3_parameter_sweep_chunk{CHUNK}_per_seed.csv"
    summary_name = "q3_parameter_sweep_summary.csv" if CHUNK is None else f"q3_parameter_sweep_chunk{CHUNK}_summary.csv"

    with (OUT / per_seed_name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["parameter", "setting", "seed", "mae", "good_pct", "degraded_pct", "no_data_pct", "numeric_pct"])
        w.writeheader()
        w.writerows(rows)

    summary = []
    for parameter, label, changes in CASES:
        subset = [r for r in rows if r["parameter"] == parameter and r["setting"] == label]
        summary.append({
            "parameter": parameter, "setting": label,
            "mae_mean": np.mean([r["mae"] for r in subset]),
            "mae_min": np.min([r["mae"] for r in subset]),
            "mae_max": np.max([r["mae"] for r in subset]),
            "good_mean": np.mean([r["good_pct"] for r in subset]),
            "degraded_mean": np.mean([r["degraded_pct"] for r in subset]),
            "no_data_mean": np.mean([r["no_data_pct"] for r in subset]),
            "good_min": np.min([r["good_pct"] for r in subset]),
            "good_max": np.max([r["good_pct"] for r in subset]),
        })
    with (OUT / summary_name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # Print a compact, grouped report that is easy to read in PowerShell.
    print("\n" + "=" * 76)
    print(f" Q3 PARAMETER SENSITIVITY REPORT  |  AVERAGE OF {SEED_COUNT} SEEDS")
    print("=" * 76)
    baseline = next(r for r in summary if r["parameter"] == "Baseline")
    print("\nBASELINE (reference result)")
    print("-" * 76)
    print(f"  MAE: {baseline['mae_mean']:.3f} BPM")
    print(f"  Good: {baseline['good_mean']:.1f}%   |   Degraded: {baseline['degraded_mean']:.1f}%   |   No data: {baseline['no_data_mean']:.1f}%")

    groups = ["Window", "Filter band", "Flat-line threshold", "SATURATION",
              "No-data fraction", "MIN_CONFIDENCE", "Cadence tolerance"]
    for group in groups:
        selected = [r for r in summary if r["parameter"] == group]
        if not selected:
            continue
        print(f"\n{group.upper()}")
        print("-" * 76)
        print(f"{'Test setting':<27} {'MAE':>8} {'Good':>9} {'Degraded':>11} {'No data':>10}")
        print("." * 76)
        for r in selected:
            print(f"{r['setting']:<27} {r['mae_mean']:>8.3f} {r['good_mean']:>8.1f}% {r['degraded_mean']:>10.1f}% {r['no_data_mean']:>9.1f}%")

    print("\nNOTES")
    print("- MAE is the average heart-rate error in BPM; lower is better.")
    print("- Good / Degraded / No data are percentages of all evaluated seconds.")
    print("- Each test changes one parameter while the other settings stay at baseline.")
    print("\nCSV files with detailed per-seed results and averages were saved in:")
    print(f"  {OUT}")
    print("=" * 76)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
