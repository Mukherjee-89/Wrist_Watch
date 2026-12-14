"""Smart-watch style replay of the pipeline: python watch.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from simulator import simulate, PHASES
from main import run_pipeline

# evaluation.py may force the picture-only "Agg" mode, so switch back to a window
if __name__ == "__main__":
    plt.switch_backend("TkAgg")

SPEED = 5   # recording seconds shown per real second
STYLE = {"good": ("#2ecc71", "SIGNAL GOOD"), "degraded": ("#f5a623", "CHECK READING"),
         "no data": ("#e74c3c", "NO SIGNAL")}

data = simulate(seed=1)
hr, flags = run_pipeline(data["ppg"], data["acc"], data["ambient"])

fig, ax = plt.subplots(figsize=(5, 6), facecolor="#101418")
ax.set(xlim=(-1.2, 1.2), ylim=(-1.4, 1.4), aspect="equal")
ax.axis("off")
ax.add_patch(Circle((0, 0), 1.12, color="#2b3138"))          # watch body
ring = Circle((0, 0), 1.0, facecolor="black", linewidth=8)    # screen
ax.add_patch(ring)

def label(y, size, color="white"):
    return ax.text(0, y, "", ha="center", va="center", fontsize=size,
                   color=color, fontweight="bold")

clock, activity = label(0.72, 13, "#9aa4af"), label(0.52, 14)
heart, number = label(0.28, 22, "#ff4d6d"), label(-0.02, 56)
unit, status = label(-0.32, 12, "#9aa4af"), label(-0.50, 12)
trend, = ax.plot([], [], color="#ff4d6d", lw=1.5)

def update(sec):
    color, message = STYLE[flags[sec]]
    ring.set_edgecolor(color)
    clock.set_text(f"{sec // 60:02d}:{sec % 60:02d}")
    activity.set_text(next(p[0] for p in PHASES if p[1] <= sec < p[2]).upper())
    heart.set_text("♥" if sec % 2 == 0 else "♡")
    number.set_text("--" if np.isnan(hr[sec]) else f"{hr[sec]:.0f}")
    unit.set_text("BPM")
    status.set_text(message)
    status.set_color(color)
    recent = hr[max(0, sec - 59):sec + 1]                     # last minute
    x = np.linspace(-0.55, 0.55, 60)[-len(recent):]
    trend.set_data(x, -0.75 + (recent - 125) / 600)

if __name__ == "__main__":
    animation = FuncAnimation(fig, update, frames=len(hr), interval=1000 / SPEED,
                              repeat=False)
    plt.show()