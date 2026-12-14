"""Compare with the true heart rate and draw the three plots."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from preprocessing import FS, align_accelerometer
from motion_removal import clean_window
from simulator import PHASES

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
