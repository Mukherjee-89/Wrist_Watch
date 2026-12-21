"""Fake 10-minute recording of one soldier, with a known true heart rate."""
import numpy as np

FS, FS_ACC, DURATION = 100, 50, 600
# (name, start_s, end_s, step_frequency_hz, arm_movement_g)
PHASES = [("rest", 0, 150, 0.0, 0.02), ("run", 150, 330, 2.6, 0.8),
          ("sprint", 330, 420, 3.1, 1.4), ("recover", 420, 600, 1.7, 0.3)]

def simulate(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(DURATION * FS) / FS
    hr = np.interp(t, [0, 150, 240, 330, 390, 420, 600], [68, 72, 140, 150, 178, 175, 95])
    beat = 2 * np.pi * np.cumsum(hr / 60) / FS          # add up frequency to get phase
    pulse = np.sin(beat) + 0.3 * np.sin(2 * beat)

    acc = 0.01 * rng.standard_normal((len(t), 3))
    for _, a, b, f, g in PHASES:
        m = (t >= a) & (t < b)
        for k, w in enumerate([1.0, 0.6, 0.4]):
            acc[m, k] += g * w * np.sin(2 * np.pi * f * t[m] + k)
    for j in (200, 260, 480):                           # jumps
        m = (t >= j) & (t < j + 3)
        acc[m, 2] += 1.5 * np.sin(2 * np.pi * 1.2 * t[m])
    motion = acc @ [0.9, 0.5, 0.3] + 0.3 * np.roll(acc[:, 0], 8)

    ambient = 1.0 + 0.5 * np.sin(2 * np.pi * t / 400)   # slow sunlight drift
    for s, size in [(100, -0.6), (280, 0.8), (450, -0.7)]:
        ambient[t >= s] += size                         # moving into/out of shade
    ambient += 0.01 * rng.standard_normal(len(t))

    ppg = pulse + motion + 1.5 * ambient + 0.15 * rng.standard_normal(len(t))
    lost = np.zeros(len(t), bool)
    for a, b in [(60, 66), (300, 315), (370, 373), (520, 540)]:  # rain / sweat
        m = (t >= a) & (t < b)
        ppg[m], lost[m] = 0.0, True
    m = (t >= 240) & (t < 245)                          # glare: sensor saturates
    ppg[m], lost[m] = 25.0, True
    m = (t >= 570) & (t < 574)                          # readings never arrive
    ppg[m], lost[m] = np.nan, True
    step_rate_hz = np.zeros(len(t))
    for _, a, b, f, _ in PHASES:
        step_rate_hz[(t >= a) & (t < b)] = f
    return {"t": t, "ppg": ppg, "acc": acc[::FS // FS_ACC], "ambient": ambient,
            "true_hr": hr, "step_rate": step_rate_hz * 60, "lost": lost}
