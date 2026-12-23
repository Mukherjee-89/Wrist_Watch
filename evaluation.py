
"""Compare estimated heart rate with true heart rate and save plots."""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import FS, align_accelerometer
from motion_removal import clean_window
from simulator import PHASES
from quality_check import (
    bad_reasons,
    bad_segments,
    REASONS,
    FLAT,
    SATURATED,
    MISSING
)


OUT = Path(__file__).parent / "results"


def print_report(data, hr, flags):
    """Print heart-rate accuracy and quality percentages."""

    hr = np.asarray(hr, dtype=float)
    flags = np.asarray(flags)

    truth = data["true_hr"][np.arange(len(hr)) * FS]

    print(
        f"{'phase':9}{'true HR':>8}{'est HR':>8}"
        f"{'MAE':>6}{'good%':>7}{'degr%':>7}{'none%':>7}"
    )

    phases = [p[:3] for p in PHASES] + [
        ("overall", 0, len(hr))
    ]

    for name, a, b in phases:

        shown = np.isfinite(hr[a:b])

        if np.any(shown):
            t = truth[a:b][shown]
            e = hr[a:b][shown]

            true_mean = t.mean()
            est_mean = e.mean()
            mae = np.abs(e - t).mean()

        else:
            true_mean = est_mean = mae = float("nan")

        f = flags[a:b]

        shares = "".join(
            f"{100 * np.mean(f == k):7.0f}"
            for k in ("good", "degraded", "no data")
        )

        print(
            f"{name:9}{true_mean:8.1f}{est_mean:8.1f}"
            f"{mae:6.1f}{shares}"
        )

    # Check whether contact-loss or saturation seconds were marked good.
    lost = data["lost"][:len(hr) * FS].reshape(
        -1, FS
    ).any(axis=1)

    if len(lost) > 1 and np.any(lost[:-1]):

        caught = np.mean(
            flags[1:][lost[:-1]] != "good"
        )

        print(
            "Contact-loss/saturation seconds NOT marked good: "
            f"{100 * caught:.0f}%"
        )

    else:
        print("No contact-loss/saturation seconds to evaluate.")


def print_second_table(hr, flags, rows=16):
    """Print a sample of second-by-second HR and quality flags."""

    hr = np.asarray(hr, dtype=float)
    flags = np.asarray(flags)

    gaps = np.flatnonzero(flags == "no data")

    if len(gaps) > 0:
        start = max(0, int(gaps[0]) - 4)
    else:
        start = 0

    end = min(start + rows, len(flags))

    print("\nHeart rate and quality for each second (sample)")
    print(f"{'Second':>7}{'Estimated heart rate':>24}  Quality")

    for sec in range(start, end):

        bpm = (
            "-"
            if np.isnan(hr[sec])
            else f"{hr[sec]:.0f} BPM"
        )

        print(
            f"{sec:7d}{bpm:>24}  {flags[sec].capitalize()}"
        )

    print(
        f"(all {len(hr)} seconds are saved in "
        "results/heart_rate_per_second.csv)"
    )


def save_csv(hr, flags):
    """Save every second's estimated HR and quality flag to CSV."""

    hr = np.asarray(hr, dtype=float)
    flags = np.asarray(flags)

    OUT.mkdir(exist_ok=True)

    with open(OUT / "heart_rate_per_second.csv", "w") as f:

        f.write("second,estimated_bpm,quality\n")

        for sec in range(len(hr)):

            bpm = (
                ""
                if np.isnan(hr[sec])
                else f"{hr[sec]:.1f}"
            )

            f.write(f"{sec},{bpm},{flags[sec]}\n")

    print("\nSaved: results/heart_rate_per_second.csv")


def print_bad_sensor_report(data):
    """Print detected bad sensor periods and detection performance."""

    ppg = data["ppg"]

    print("\nBad sensor readings found in the PPG signal")

    print(
        f"{'from (s)':>9}{'to (s)':>8}"
        f"{'length':>8}  What it means"
    )

    for reason, a, b in bad_segments(ppg):

        print(
            f"{a:9.1f}{b:8.1f}{b - a:7.1f}s  "
            f"{REASONS[reason]}"
        )

    found = bad_reasons(ppg) != 0
    lost = data["lost"]

    if np.any(lost):
        detected = 100 * found[lost].mean()
    else:
        detected = float("nan")

    good_samples = ~lost

    if np.any(good_samples):
        false_alarms = 100 * found[good_samples].mean()
    else:
        false_alarms = float("nan")

    print(
        f"True fault samples detected: {detected:.0f}%   "
        f"False alarms (good signal called bad): "
        f"{false_alarms:.0f}%"
    )


def print_worst_error_report(data, hr, flags, stretch_s=10):
    """Report the largest individual error and worst error interval."""

    hr = np.asarray(hr, dtype=float)
    flags = np.asarray(flags)

    truth = data["true_hr"][np.arange(len(hr)) * FS]

    valid = np.isfinite(hr) & np.isfinite(truth)

    print("\nWorst heart-rate estimation error")

    if not np.any(valid):
        print("No valid heart-rate estimates are available.")
        return

    errors = np.full(len(hr), np.nan)

    errors[valid] = np.abs(hr[valid] - truth[valid])

    # Find the largest error at one second.
    worst_sec = int(np.nanargmax(errors))

    phase_name = next(
        (
            name
            for name, start, end, *_ in PHASES
            if start <= worst_sec < end
        ),
        "unknown"
    )

    print(
        f"Largest single-second error: second {worst_sec} "
        f"({phase_name}), true={truth[worst_sec]:.1f} BPM, "
        f"estimated={hr[worst_sec]:.1f} BPM, "
        f"absolute error={errors[worst_sec]:.1f} BPM, "
        f"flag={flags[worst_sec]}"
    )

    # Find the stretch_s-second interval with the highest mean error.
    stretch_s = max(1, min(int(stretch_s), len(hr)))

    window_errors = np.convolve(
        np.nan_to_num(errors, nan=0.0),
        np.ones(stretch_s),
        mode="valid"
    )

    valid_counts = np.convolve(
        valid.astype(int),
        np.ones(stretch_s, dtype=int),
        mode="valid"
    )

    eligible = valid_counts == stretch_s

    if np.any(eligible):

        mean_errors = np.full(
            len(window_errors),
            -np.inf
        )

        mean_errors[eligible] = (
            window_errors[eligible] / stretch_s
        )

        start = int(np.argmax(mean_errors))
        end = start + stretch_s

        stretch_phase = next(
            (
                name
                for name, a, b, *_ in PHASES
                if a <= start < b
            ),
            "unknown"
        )

        print(
            f"Worst {stretch_s}-second stretch: "
            f"seconds {start}-{end - 1} ({stretch_phase}), "
            f"mean absolute error={mean_errors[start]:.1f} BPM"
        )

        print(
            f"  True HR range: "
            f"{np.min(truth[start:end]):.1f}-"
            f"{np.max(truth[start:end]):.1f} BPM"
        )

        print(
            f"  Estimated HR range: "
            f"{np.min(hr[start:end]):.1f}-"
            f"{np.max(hr[start:end]):.1f} BPM"
        )

        print(
            "  Quality flags in this stretch: "
            + ", ".join(
                f"{name}={int(np.sum(flags[start:end] == name))}"
                for name in ("good", "degraded", "no data")
            )
        )

    else:

        print(
            f"No complete {stretch_s}-second stretch has "
            "valid estimates for every second."
        )

    print(
        "Cause is not inferred automatically. Inspect the "
        "corresponding PPG, cleaned PPG and quality plots to "
        "investigate motion noise, cadence overlap, poor signal "
        "quality or tracking lag."
    )


def runs(mask):
    """Return start and end positions of consecutive True values."""

    edges = np.flatnonzero(
        np.diff(np.r_[0, mask.astype(int), 0])
    )

    return list(zip(edges[::2], edges[1::2]))


def save_plots(data, hr, flags):
    """Generate and save the project's evaluation graphs."""

    hr = np.asarray(hr, dtype=float)
    flags = np.asarray(flags)

    OUT.mkdir(exist_ok=True)

    sec = np.arange(len(hr))

    truth = data["true_hr"][sec * FS]

    m = slice(200 * FS, 210 * FS)

    acc = align_accelerometer(
        data["acc"],
        len(data["ppg"])
    )

    # 1. Raw PPG and cleaned PPG.
    fig, ax = plt.subplots(
        2, 1,
        figsize=(12, 6),
        sharex=True
    )

    ax[0].plot(data["t"][m], data["ppg"][m])
    ax[0].set_title("Raw PPG (running)")

    ax[1].plot(
        data["t"][m],
        clean_window(
            data["ppg"][m],
            acc[m],
            data["ambient"][m]
        )
    )

    ax[1].set_title("Cleaned PPG")
    ax[1].set_xlabel("seconds")

    fig.tight_layout()
    fig.savefig(OUT / "raw_vs_cleaned.png", dpi=110)
    plt.close(fig)

    # 2. True HR versus estimated HR.
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(sec, truth, "k", label="true")
    ax.plot(sec, hr, ".", label="estimated")

    valid = np.isfinite(hr) & np.isfinite(truth)

    if np.any(valid):

        errors = np.full(len(hr), np.nan)
        errors[valid] = np.abs(hr[valid] - truth[valid])

        window_s = min(10, len(hr))

        sums = np.convolve(
            np.nan_to_num(errors, nan=0.0),
            np.ones(window_s),
            mode="valid"
        )

        counts = np.convolve(
            valid.astype(int),
            np.ones(window_s),
            mode="valid"
        )

        eligible = counts == window_s

        if np.any(eligible):

            means = np.full(len(sums), -np.inf)
            means[eligible] = sums[eligible] / window_s

            worst_start = int(np.argmax(means))

            ax.axvspan(
                worst_start,
                worst_start + window_s - 1,
                color="red",
                alpha=0.12,
                label="worst 10-second error stretch"
            )

    ax.set(
        title="True vs estimated heart rate",
        xlabel="seconds",
        ylabel="bpm"
    )

    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "true_vs_estimated.png", dpi=110)
    plt.close(fig)


    # 2b. Question 2(a): final 60 seconds with true HR, estimated HR and cadence.
    fig, ax1 = plt.subplots(figsize=(12, 5))
    q2_start, q2_end = 540, min(600, len(hr))
    q2 = (sec >= q2_start) & (sec < q2_end)

    ax1.plot(sec[q2], truth[q2], label="True heart rate", linewidth=2)
    ax1.plot(sec[q2], hr[q2], label="Estimated heart rate", linewidth=1.8)
    ax1.axvspan(575, 584, color="orange", alpha=0.18,
                label="Instructor-highlighted interval (575–584 s)")
    ax1.axvline(583, color="black", linestyle="--", linewidth=1,
                label="Second 583")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Heart rate (BPM)")
    ax1.set_title("Question 2(a): True HR, estimated HR and step rate (540–600 s)")
    ax1.grid(True, alpha=0.25)

    cadence = data.get("measured_step_rate")
    if cadence is not None:
        cadence_per_second = np.array([
            np.nanmean(cadence[i * FS:(i + 1) * FS])
            if np.isfinite(cadence[i * FS:(i + 1) * FS]).any()
            else np.nan
            for i in range(len(hr))
        ])
        ax2 = ax1.twinx()
        ax2.plot(sec[q2], cadence_per_second[q2], color="tab:green",
                 linestyle=":", linewidth=1.8, label="Accelerometer-derived step rate")
        ax2.set_ylabel("Step rate (steps/min)")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    else:
        ax1.legend(loc="best")

    fig.tight_layout()
    fig.savefig(OUT / "q2_true_estimated_step_rate_540_600.png", dpi=160)
    plt.close(fig)

    # 3. Quality flags over time.
    fig, ax = plt.subplots(figsize=(12, 3))

    levels = {
        "no data": 0,
        "degraded": 1,
        "good": 2
    }

    ax.step(
        sec,
        [levels[f] for f in flags],
        where="post"
    )

    ax.fill_between(
        data["t"],
        0,
        2,
        where=data["lost"],
        color="red",
        alpha=0.2
    )

    ax.set_yticks(
        list(levels.values()),
        list(levels.keys())
    )

    ax.set(
        title="Quality flags (red = true contact loss or saturation)",
        xlabel="seconds"
    )

    fig.tight_layout()
    fig.savefig(OUT / "quality_flags.png", dpi=110)
    plt.close(fig)

    # 4. Heart rate coloured by quality flag.
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(sec, truth, color="0.6", label="true")

    for name, color in [
        ("good", "#2ecc71"),
        ("degraded", "#f5a623")
    ]:

        pick = flags == name

        ax.plot(
            sec[pick],
            hr[pick],
            ".",
            color=color,
            label=f"estimate ({name})"
        )

    no_data = flags == "no data"

    for a, b in runs(no_data):

        ax.axvspan(
            a,
            b,
            color="#e74c3c",
            alpha=0.25
        )

    ax.plot(
        [],
        [],
        "s",
        color="#e74c3c",
        alpha=0.4,
        label="no data (no value shown)"
    )

    ax.set(
        title="Heart rate with quality flag for every second",
        xlabel="seconds",
        ylabel="bpm"
    )

    ax.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    fig.savefig(OUT / "heart_rate_with_quality.png", dpi=110)
    plt.close(fig)

    # 5. Raw PPG with detected bad sensor readings.
    colors = {
        FLAT: "#f5a623",
        SATURATED: "#e74c3c",
        MISSING: "#8e44ad"
    }

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        data["t"],
        data["ppg"],
        lw=0.5,
        color="#1f77b4"
    )

    ax.set_ylim(-8, 8)

    shown = set()

    for reason, a, b in bad_segments(data["ppg"]):

        label = (
            None
            if reason in shown
            else REASONS[reason]
        )

        ax.axvspan(
            a,
            b,
            color=colors[reason],
            alpha=0.45,
            label=label
        )

        shown.add(reason)

    ax.set(
        title="Raw PPG with detected bad readings",
        xlabel="seconds",
        ylabel="PPG"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "bad_sensor_detection.png", dpi=110)
    plt.close(fig)

    print("\nSaved evaluation graphs in the results folder.")


def save_q2_fix_comparison(data, original_hr, revised_hr):
    """Save Q2(c) comparison of 100% and 50% motion subtraction."""
    OUT.mkdir(exist_ok=True)
    sec = np.arange(len(revised_hr))
    truth = data["true_hr"][sec * FS]
    mask = (sec >= 540) & (sec < min(600, len(sec)))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sec[mask], truth[mask], label="True heart rate", linewidth=2)
    ax.plot(sec[mask], np.asarray(original_hr)[mask], label="Original: 100% motion subtraction")
    ax.plot(sec[mask], np.asarray(revised_hr)[mask], label="Revised: 50% motion subtraction")
    ax.axvspan(575, 584, color="orange", alpha=0.18, label="Highlighted interval (575–584 s)")
    ax.axvline(583, color="black", linestyle="--", linewidth=1, label="Second 583")
    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Heart rate (BPM)")
    ax.set_title("Question 2(c): Before and after motion-removal change (540–600 s)")
    ax.grid(True, alpha=0.25); ax.legend(loc="best"); fig.tight_layout()
    fig.savefig(OUT / "q2_fix_before_after_540_600.png", dpi=160); plt.close(fig)
