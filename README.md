# Wrist heart-rate monitor — assignment project (Questions 1–5)

This repository contains the shared Python pipeline and experiments for the wrist-worn
heart-rate monitoring assignment. Question 1 uses the separate real-sensor dataset;
Questions 2–4 use the 600-second simulated dataset; Question 5 is a written architecture
proposal (no implementation is claimed).

## Setup

Use Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

## Run the experiments

### Question 2 — error investigation and motion-removal comparison

```bash
python main.py
```

The script compares 100% and 50% subtraction of the estimated accelerometer-correlated
motion component on the same simulated recording (seed 1). It then leaves the shared
pipeline at 50% motion subtraction and prints MAE and Good/Degraded/No data percentages.

The 50% setting means half of the estimated motion component is subtracted. It does
**not** mean that the accelerometer sampling frequency is halved. PPG is sampled at
100 Hz; accelerometer is originally sampled at 50 Hz and resampled to 100 Hz to align
with PPG.

Important outputs in `results/`:
- `q2_fix_before_after_540_600.png` — true HR and original/revised estimates.
- `q2_true_estimated_step_rate_540_600.png` — true HR, estimated HR and step rate.
- `raw_vs_cleaned.png` — example raw and cleaned PPG.
- `true_vs_estimated.png` — true and estimated HR over the recording.
- `quality_flags.png` and `heart_rate_with_quality.png` — quality status over time.
- `heart_rate_per_second.csv` — per-second estimates and flags.

### Question 3 — one-parameter-at-a-time sensitivity sweep

```bash
python q3_parameter_sweep.py
```

The script runs each setting independently on seeds 0–4. All other settings are reset
to the baseline for each case. The Q2 motion-subtraction setting is held at 50%.
For Q3, the assignment's baseline cadence-overlap tolerance is 5 BPM.

The sweep covers:
- Window: 4, 8 and 16 seconds.
- Filter band: baseline 0.7–3.5 Hz, half and double.
- Flat-line threshold: 0.01 and 0.04 (baseline 0.02).
- No-data fraction: half, double, 10× lower and 10× higher.
- `MIN_CONFIDENCE`: half, double, 10× lower and 10× higher.
- Cadence tolerance: half, double, 10× lower and 10× higher (baseline 5 BPM).
- `SATURATION`: half and double (baseline 20).

Outputs:
- `results/q3_parameter_sweep_summary.csv` — mean metrics across five seeds.
- `results/q3_parameter_sweep_per_seed.csv` — metrics for each seed and setting.

The flat-line and saturation experiments are included, but this simulator creates exact
flat contact-loss intervals and does not create saturation events. Therefore, their
threshold changes may show no difference. That is a limitation of this simulated data,
not evidence that the checks are unnecessary on real hardware.

### Question 4 — confidence threshold

```bash
python q4_confidence_experiment.py
```

Runs `MIN_CONFIDENCE` values 0.45, 0.90 and 0.20 across seeds 0–4, with the Q2
motion-subtraction setting held at 50%. It creates:
- `results/q4_confidence_summary.csv`
- `results/q4_confidence_per_seed.csv`
- `results/q4_confidence_thresholds.png`

Confidence measures how concentrated the cleaned signal's spectral power is around
the selected FFT peak. It does not use the known true heart rate. The true HR is used
only by evaluation to calculate error metrics.

### Question 1 — real sensor data

Question 1 is run separately with the real-sensor package and dataset. Its output
compares quality flags before and after supplying accelerometer-derived step rate.
The real-sensor data and script are not included in this simulated Q2–Q4 pipeline folder.

### Question 5 — 50-soldier architecture note

Question 5 is a design explanation, not a working 50-device deployment. The proposed
design uses local wearable processing, timestamped data packets, temporary local
buffering during network loss, a cloud service for storage/aggregation, and a dashboard
that marks stale or unreliable readings clearly.

## Tests

Run the automated tests from the repository root:

```bash
python -m pytest
```

The test checks that a clean 1.2 Hz signal is estimated at approximately 72 BPM and
that the confidence value is within its valid 0–1 range.

## Reproducibility and interpretation

- The simulator produces a 600-second recording with known ground-truth HR.
- MAE is calculated over seconds where a numeric estimate exists.
- Good/Degraded/No data percentages are calculated over all seconds.
- A quality flag is not the same as numerical accuracy: a high-confidence estimate
  can still be wrong.
- Results depend on the simulator and chosen parameters; they should not be presented
  as clinical validation or real-world soldier-monitoring performance.

## Before pushing to GitHub

1. Run `python main.py`.
2. Run `python q3_parameter_sweep.py` and wait for the five-seed sweep to finish.
3. Run `python q4_confidence_experiment.py` and wait for all five seeds to finish.
4. Run `python -m pytest`.
5. Check that the Q3 CSV files and Q4 CSV/PNG files exist in `results/`.

The Q3 and Q4 output files are intentionally not pre-filled with older, incompatible
results. Generate them from the current scripts before committing the final experiment
results. Do not commit partial CSV files from interrupted runs.
