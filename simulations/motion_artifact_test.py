
import numpy as np
import matplotlib.pyplot as plt

from realistic_ppg import RealisticPPGSimulator
from scipy.signal import find_peaks


# -----------------------------------------
# 1. Generate clean PPG
# -----------------------------------------

simulator = RealisticPPGSimulator(
    sampling_rate=100,
    duration=30,
    heart_rate=72,
    variability=0.025,
    noise_level=0.025
)

time = simulator.time
fs = simulator.fs

clean_ppg, beat_times = simulator.generate_ppg()


# -----------------------------------------
# 2. Simulate wrist movement
# -----------------------------------------

rng = np.random.default_rng(42)

movement = np.zeros(len(time))

# Movement occurs between 6-11 and 18-25 seconds
movement_periods = [
    (6, 11),
    (18, 25)
]

for start, end in movement_periods:

    mask = (time >= start) & (time <= end)

    local_time = time[mask] - start

    movement[mask] = (
        0.30 * np.sin(2 * np.pi * 1.1 * local_time)
        + 0.15 * np.sin(2 * np.pi * 2.2 * local_time)
        + 0.10 * rng.normal(0, 1, np.sum(mask))
    )


# -----------------------------------------
# 3. Contaminate PPG
# -----------------------------------------

noisy_ppg = clean_ppg + movement


# -----------------------------------------
# 4. Simulate accelerometer movement signal
# -----------------------------------------

acceleration = (
    0.02 * rng.normal(0, 1, len(time))
    + np.abs(movement) * 2
)


# -----------------------------------------
# 5. Perform naive peak detection
# -----------------------------------------

clean_peaks, _ = find_peaks(
    clean_ppg,
    distance=int(fs * 0.5),
    prominence=0.15
)

noisy_peaks, _ = find_peaks(
    noisy_ppg,
    distance=int(fs * 0.5),
    prominence=0.15
)


print("\nMOTION ARTIFACT TEST")
print("-" * 40)

print("Clean signal peaks:", len(clean_peaks))
print("Contaminated signal peaks:", len(noisy_peaks))


# -----------------------------------------
# 6. Plot results
# -----------------------------------------

fig, axes = plt.subplots(3, 1, figsize=(14, 10))

axes[0].plot(time, clean_ppg)
axes[0].set_title("Clean PPG Signal")

axes[1].plot(time, noisy_ppg, label="Motion contaminated PPG")
axes[1].scatter(
    time[noisy_peaks],
    noisy_ppg[noisy_peaks],
    color="red",
    marker="x",
    s=35,
    label="Detected peaks"
)
axes[1].set_title("PPG with Motion Artifacts")
axes[1].legend()

axes[2].plot(time, acceleration)
axes[2].set_title("Simulated BMI270 Movement Signal")

for ax in axes:
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

plt.tight_layout()
plt.show()
