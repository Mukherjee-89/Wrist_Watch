import numpy as np
from heart_rate import estimate_hr

def test_clean_sine_wave_returns_expected_heart_rate():
    fs = 100
    t = np.arange(8 * fs) / fs
    bpm, confidence = estimate_hr(np.sin(2 * np.pi * 1.2 * t))
    assert abs(bpm - 72) < 1.5
    assert 0 <= confidence <= 1
