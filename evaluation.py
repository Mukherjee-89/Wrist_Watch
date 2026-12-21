"""Compare with the true heart rate and draw the three plots."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from preprocessing import FS, align_accelerometer
from motion_removal import clean_window
from simulator import PHASES
from quality_check import bad_reasons, bad_segments, REASONS, FLAT, SATURATED, MISSING

OUT = Path(__file__).parent / "results"

def print_report(data, hr, flags):
    truth = data["true_hr"][np.arange(len(hr)) * FS]
    print(f"{'phase':9}{'true HR':>8}{'est HR':>8}{'MAE':>6}{'good%':>7}{'degr%':>7}{'none%':>7}")
    for name, a, b in [p[:3] for p in PHASES] + [("overall", 0, 600)]:
        shown = ~np.isnan(hr[a:b])       # compare only where a number exists
        t, e, f = truth[a:b][shown], hr[a:b][shown], flags[a:b]
        shares = "".join(f"{100 * np.mean(f == k):7.0f}" for k in ("good", "degraded", "no data"))
        print(f"{name:9}{t.mean():8.1f}{e.mean():8.1f}{np.abs(e - t).mean():6.1f}{shares}")
    lost = data["lost"][:len(hr) * FS].reshape(-1, FS).any(axis=1)
    # the value at second k uses data up to k, so compare with the second before
    caught = np.mean(flags[1:][lost[:-1]] != "good")
    print(f"Contact-loss/saturation seconds NOT marked good: {100 * caught:.0f}%")

def print_second_table(hr, flags, rows=16):
    """Part 3 table: second, estimated heart rate, quality flag.
    Starts a few seconds before the first 'no data' so all flags show up."""
    first_gap = next(i for i in range(10, len(flags)) if flags[i] == "no data")
    start = max(0, first_gap - 4)
    print("\nHeart rate and quality for each second (sample)")
    print(f"{'Second':>7}{'Estimated heart rate':>24}  Quality")
    for sec in range(start, start + rows):
        bpm = "-" if np.isnan(hr[sec]) else f"{hr[sec]:.0f} BPM"
        print(f"{sec:7d}{bpm:>24}  {flags[sec].capitalize()}")
    print(f"(all {len(hr)} seconds are saved in results/heart_rate_per_second.csv)")

def save_csv(hr, flags):
    OUT.mkdir(exist_ok=True)
    with open(OUT / "heart_rate_per_second.csv", "w") as f:
        f.write("second,estimated_bpm,quality\n")
        for sec in range(len(hr)):
            bpm = "" if np.isnan(hr[sec]) else f"{hr[sec]:.1f}"
            f.write(f"{sec},{bpm},{flags[sec]}\n")

def print_bad_sensor_report(data):
    """Part D: list every bad stretch the program found, and why."""
    ppg = data["ppg"]
    print("\nBad sensor readings found in the PPG signal")
    print(f"{'from (s)':>9}{'to (s)':>8}{'length':>8}  What it means")
    for reason, a, b in bad_segments(ppg):
        print(f"{a:9.1f}{b:8.1f}{b - a:7.1f}s  {REASONS[reason]}")
    found = bad_reasons(ppg) != 0
    lost = data["lost"]
    print(f"True fault samples detected: {100 * found[lost].mean():.0f}%   "
          f"False alarms (good signal called bad): {100 * (~lost[found]).mean():.0f}%")

def save_plots(data, hr, flags):
    OUT.mkdir(exist_ok=True)
    sec = np.arange(len(hr))
    truth = data["true_hr"][sec * FS]
    m = slice(200 * FS, 210 * FS)
    acc = align_accelerometer(data["acc"], len(data["ppg"]))

    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(data["t"][m], data["ppg"][m]); ax[0].set_title("Raw PPG (running)")
    ax[1].plot(data["t"][m], clean_window(data["ppg"][m], acc[m], data["ambient"][m]))
    ax[1].set_title("Cleaned PPG"); ax[1].set_xlabel("seconds")
    fig.tight_layout(); fig.savefig(OUT / "raw_vs_cleaned.png", dpi=110)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sec, truth, "k", label="true")
    ax.plot(sec, hr, ".", label="estimated")
    ax.set(title="True vs estimated heart rate", xlabel="seconds", ylabel="bpm"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "true_vs_estimated.png", dpi=110)

    fig, ax = plt.subplots(figsize=(12, 3))
    levels = {"no data": 0, "degraded": 1, "good": 2}
    ax.step(sec, [levels[f] for f in flags], where="post")
    ax.fill_between(data["t"], 0, 2, where=data["lost"], color="red", alpha=0.2)
    ax.set_yticks(list(levels.values()), list(levels))
    ax.set(title="Quality flags (red = true contact loss or saturation)", xlabel="seconds")
    fig.tight_layout(); fig.savefig(OUT / "quality_flags.png", dpi=110)

    # Part 3: heart rate coloured by quality flag
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sec, truth, color="0.6", label="true")
    for name, color in [("good", "#2ecc71"), ("degraded", "#f5a623")]:
        pick = np.array([f == name for f in flags])
        ax.plot(sec[pick], hr[pick], ".", color=color, label=f"estimate ({name})")
    for a, b in runs(np.array([f == "no data" for f in flags])):
        ax.axvspan(a, b, color="#e74c3c", alpha=0.25)
    ax.plot([], [], "s", color="#e74c3c", alpha=0.4, label="no data (no value shown)")
    ax.set(title="Heart rate with quality flag for every second", xlabel="seconds", ylabel="bpm")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "heart_rate_with_quality.png", dpi=110)

    # Part D: where the program found bad sensor readings
    colors = {FLAT: "#f5a623", SATURATED: "#e74c3c", MISSING: "#8e44ad"}
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(data["t"], data["ppg"], lw=0.5, color="#1f77b4")
    ax.set_ylim(-8, 8)
    shown = set()
    for reason, a, b in bad_segments(data["ppg"]):
        label = None if reason in shown else REASONS[reason]
        ax.axvspan(a, b, color=colors[reason], alpha=0.45, label=label)
        shown.add(reason)
    ax.set(title="Raw PPG with detected bad readings (saturated peak is cut off at +/-8)",
           xlabel="seconds", ylabel="PPG")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "bad_sensor_detection.png", dpi=110)

def runs(mask):
    """Start and end second of every run of True in a per-second mask."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))
