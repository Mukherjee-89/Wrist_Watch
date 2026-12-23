
import numpy as np
from simulator import simulate
from preprocessing import FS, align_accelerometer
from motion_removal import step_rate_from_acc
from main import run_pipeline
for seed in range(5):
    d = simulate(seed=seed)
    cadence = step_rate_from_acc(align_accelerometer(d["acc"], len(d["ppg"])))
    hr, flags = run_pipeline(d["ppg"], d["acc"], d["ambient"], cadence)
    truth = d["true_hr"][np.arange(len(hr))*FS]
    valid = np.isfinite(hr)
    mae = np.mean(np.abs(hr[valid]-truth[valid]))
    window = slice(570,585)
    local_mae = np.mean(np.abs(hr[window]-truth[window]))
    print(seed, f"{mae:.3f}", f"{local_mae:.3f}", flags[583], f"{hr[583]:.2f}", f"{abs(hr[583]-truth[583]):.2f}", int(np.sum(flags=="good")), int(np.sum(flags=="degraded")), int(np.sum(flags=="no data")))
