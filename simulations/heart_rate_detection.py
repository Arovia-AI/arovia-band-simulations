
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from max86141_simulator import MAX86141Simulator


# -----------------------------------------
# 1. Generate simulated PPG
# -----------------------------------------

simulator = MAX86141Simulator(
    sampling_rate=100,
    duration=30,
    heart_rate=72
)

time = simulator.time
green_ppg = simulator.generate_ppg("green")


# -----------------------------------------
# 2. Detect heartbeat peaks
# -----------------------------------------

minimum_distance = int(100 * 60 / 120)

peaks, properties = find_peaks(
    green_ppg,
    distance=minimum_distance,
    prominence=0.5
)


# -----------------------------------------
# 3. Calculate time between heartbeats
# -----------------------------------------

peak_times = time[peaks]

if len(peak_times) >= 2:

    intervals = np.diff(peak_times)

    # Convert intervals into BPM
    instantaneous_bpm = 60 / intervals

    average_bpm = 60 / np.mean(intervals)

    print("\nHEART RATE ANALYSIS")
    print("-" * 35)

    print("Detected beats:", len(peaks))
    print("Average heart rate:", round(average_bpm, 2), "BPM")
    print("Minimum interval:", round(np.min(intervals), 3), "seconds")
    print("Maximum interval:", round(np.max(intervals), 3), "seconds")

else:
    print("Not enough peaks detected.")


# -----------------------------------------
# 4. Visualize detected heartbeats
# -----------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    time,
    green_ppg,
    label="Green PPG",
    linewidth=1
)

plt.scatter(
    peak_times,
    green_ppg[peaks],
    color="red",
    marker="x",
    s=70,
    label="Detected heartbeats"
)

plt.title("PPG Heartbeat Detection")
plt.xlabel("Time (seconds)")
plt.ylabel("Signal amplitude")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
