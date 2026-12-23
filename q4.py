"""Question 4: confidence threshold experiment using the shared pipeline."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import quality_check, motion_removal
from simulator import simulate
from preprocessing import FS, align_accelerometer
from motion_removal import step_rate_from_acc
from main import run_pipeline

ROOT = Path(__file__).parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEEDS = range(5)  # Assignment requires seeds 0 through 4.
THRESHOLDS = (0.45, 0.90, 0.20)
rows = []
for threshold in THRESHOLDS:
    for seed in SEEDS:
        quality_check.MIN_CONFIDENCE = threshold
        quality_check.CADENCE_OVERLAP_BPM = 5.0
        motion_removal.MOTION_SUBTRACTION = 0.5
        data = simulate(seed=seed)
        acc = align_accelerometer(data["acc"], len(data["ppg"]))
        cadence = step_rate_from_acc(acc, window_s=8)
        hr, flags = run_pipeline(data["ppg"], data["acc"], data["ambient"], cadence)
        truth = data["true_hr"][np.arange(len(hr)) * FS]
        valid = np.isfinite(hr)
        rows.append({"threshold": threshold, "seed": seed,
                     "mae_bpm": float(np.mean(np.abs(hr[valid]-truth[valid]))) if valid.any() else float("nan"),
                     "good_pct": 100*float(np.mean(flags == "good")),
                     "degraded_pct": 100*float(np.mean(flags == "degraded")),
                     "no_data_pct": 100*float(np.mean(flags == "no data"))})

with (OUT / "q4_confidence_per_seed.csv").open("w", newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary=[]
for t in THRESHOLDS:
    group=[r for r in rows if r["threshold"] == t]
    summary.append({"MIN_CONFIDENCE":t,
                    "MAE_BPM":np.mean([r["mae_bpm"] for r in group]),
                    "good_pct":np.mean([r["good_pct"] for r in group]),
                    "degraded_pct":np.mean([r["degraded_pct"] for r in group]),
                    "no_data_pct":np.mean([r["no_data_pct"] for r in group])})
with (OUT / "q4_confidence_summary.csv").open("w", newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

fig, ax = plt.subplots(figsize=(8,4.5))
x=np.arange(len(summary)); width=0.24
for i,(key,label) in enumerate([("good_pct","Good"),("degraded_pct","Degraded"),("no_data_pct","No data")]):
    ax.bar(x+(i-1)*width,[r[key] for r in summary],width,label=label)
ax.set_xticks(x,[str(r["MIN_CONFIDENCE"]) for r in summary])
ax.set_xlabel("MIN_CONFIDENCE threshold")
ax.set_ylabel("Share of seconds (%)")
ax.set_title("Q4: Confidence threshold changes quality labels")
ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout()
fig.savefig(OUT/"q4_confidence_thresholds.png",dpi=160); plt.close(fig)

print("Q4 — mean results across seeds 0–4")
for r in summary:
    print(f"MIN_CONFIDENCE={r['MIN_CONFIDENCE']:.2f} | MAE={r['MAE_BPM']:.2f} BPM | "
          f"good={r['good_pct']:.1f}% | degraded={r['degraded_pct']:.1f}% | no-data={r['no_data_pct']:.1f}%")
