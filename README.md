# Trustworthy heart rate from a wrist sensor

## What it does and why
Gives one heart rate per second with a quality flag. Wrist optical signals are disturbed by arm
movement, outside light and lost contact, so a commander must know when not to trust a number.

## Simulated data (10 minutes: rest, run, sprint, recover)
PPG (100 Hz), 3-axis accelerometer (50 Hz), ambient light (100 Hz), a known true heart rate,
jumps, shade steps, sunlight drift, random noise, contact dropouts and one saturation segment.

## Pipeline and algorithms
1. Resample the accelerometer to 100 Hz; detect flat or saturated samples and bridge them.
2. Band-pass 0.7-3.5 Hz (42-210 bpm): keeps plausible heart rates, removes drift and fast noise.
3. Least squares removes what the ambient and accelerometer signals (with small delays) explain.
4. FFT on an 8 s window, stepped every 1 s, picks the strongest peak near the last trusted value.
5. Flags: `no data` if over 40% of the window or the last 2 s is bad; `degraded` if over 10% is
   bad, the peak is weak or the value jumps over 10 bpm; otherwise `good`.

## Install and run
    pip install -r requirements.txt
    python main.py
Tests: `python -m pytest`. Plots are saved in `results/`.

## Results (seed 1; MAE covers good and degraded values)
```
phase     true HR  est HR   MAE  good%  degr%  none%
rest         70.1    70.0   0.5     85      3     11
run         121.9   120.0   2.1     81      4     14
sprint      168.0   167.2   1.4     89      9      2
recover     136.8   138.8   2.2     79      8     13
overall     120.9   120.9   1.6     83      6     11
Contact-loss/saturation seconds NOT marked good: 100%
```

## Known limitations
- Step rate close to heart rate: motion removal can remove the heartbeat too.
- Simulated motion and light leak in linearly, which flatters least squares. Not tested on real data.
- No value in the first 8 s or for a few seconds after contact returns.
- The estimate lags when heart rate changes quickly.
- Thresholds were chosen by hand.
