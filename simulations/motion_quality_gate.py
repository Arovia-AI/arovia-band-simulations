
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from realistic_ppg import RealisticPPGSimulator


# -----------------------------------------
# 1. Generate PPG
# -----------------------------------------

rng = np.random.default_rng(42)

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
# 2. Simulate movement artifacts
# -----------------------------------------

movement = np.zeros(len(time))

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


noisy_ppg = clean_ppg + movement


# -----------------------------------------
# 3. Simulate movement intensity
# -----------------------------------------

acceleration = (
    0.02 * rng.normal(0, 1, len(time))
    + np.abs(movement) * 2
)


# -----------------------------------------
# 4. Calculate movement intensity
#    over 1-second windows
# -----------------------------------------

window_size = fs

window_count = int(np.ceil(len(time) / window_size))

movement_rms = np.zeros(window_count)
motion_flag = np.zeros(window_count, dtype=bool)

THRESHOLD = 0.15

for i in range(window_count):

    start = i * window_size
    end = min(start + window_size, len(time))

    window = acceleration[start:end]

    movement_rms[i] = np.sqrt(
        np.mean(window ** 2)
    )

    motion_flag[i] = movement_rms[i] > THRESHOLD


# -----------------------------------------
# 5. Detect PPG peaks
# -----------------------------------------

peaks, _ = find_peaks(
    noisy_ppg,
    distance=int(fs * 0.5),
    prominence=0.15
)


# -----------------------------------------
# 6. Classify detected peaks
# -----------------------------------------

accepted_peaks = []
rejected_peaks = []

for peak in peaks:

    window_index = min(
        int(time[peak] // 1),
        window_count - 1
    )

    if motion_flag[window_index]:
        rejected_peaks.append(peak)
    else:
        accepted_peaks.append(peak)


accepted_peaks = np.array(accepted_peaks, dtype=int)
rejected_peaks = np.array(rejected_peaks, dtype=int)


# -----------------------------------------
# 7. Display results
# -----------------------------------------

print("\nMOTION-AWARE QUALITY GATE")
print("-" * 40)

print("Total detected peaks:", len(peaks))
print("Accepted peaks:", len(accepted_peaks))
print("Rejected peaks:", len(rejected_peaks))

print("High-motion windows:", np.sum(motion_flag))
print("Low-motion windows:", np.sum(~motion_flag))

print("Movement RMS threshold:", THRESHOLD)


# -----------------------------------------
# 8. Visualize
# -----------------------------------------

fig, axes = plt.subplots(3, 1, figsize=(14, 11))

# PPG with accepted and rejected peaks
axes[0].plot(time, noisy_ppg, label="Noisy PPG")

if len(accepted_peaks):
    axes[0].scatter(
        time[accepted_peaks],
        noisy_ppg[accepted_peaks],
        color="green",
        label="Accepted peaks",
        s=45
    )

if len(rejected_peaks):
    axes[0].scatter(
        time[rejected_peaks],
        noisy_ppg[rejected_peaks],
        color="red",
        marker="x",
        label="Rejected peaks",
        s=55
    )

axes[0].set_title("Motion-Aware PPG Peak Classification")
axes[0].legend()


# Accelerometer proxy
axes[1].plot(time, acceleration)
axes[1].set_title("Simulated Movement Intensity")


# Window RMS
window_times = np.arange(window_count) + 0.5

axes[2].bar(
    window_times,
    movement_rms,
    width=0.8
)

axes[2].axhline(
    THRESHOLD,
    linestyle="--",
    color="red",
    label="Motion threshold"
)

axes[2].set_title("Movement RMS per 1-Second Window")
axes[2].set_xlabel("Time (seconds)")
axes[2].legend()

for ax in axes:
    ax.grid(True)
    ax.set_ylabel("Amplitude")

plt.tight_layout()
plt.show()
