
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


class RealisticPPGSimulator:

    def __init__(
        self,
        sampling_rate=100,
        duration=30,
        heart_rate=72,
        variability=0.025,
        noise_level=0.025
    ):
        self.fs = sampling_rate
        self.duration = duration
        self.heart_rate = heart_rate
        self.variability = variability
        self.noise_level = noise_level

        self.time = np.arange(
            0, duration, 1 / sampling_rate
        )

    def generate_beat_times(self):

        average_interval = 60 / self.heart_rate

        beat_times = [0.0]

        while beat_times[-1] < self.duration:

            variation = np.random.normal(
                0, self.variability
            )

            interval = average_interval + variation

            beat_times.append(
                beat_times[-1] + interval
            )

        return np.array(beat_times)

    def generate_ppg(self):

        beat_times = self.generate_beat_times()

        signal = np.zeros(len(self.time))

        for beat in beat_times:

            relative_time = self.time - beat

            # Main systolic pulse
            systolic = 0.8 * np.exp(
                -0.5 * ((relative_time - 0.18) / 0.055) ** 2
            )

            # Secondary reflected wave
            reflected = 0.20 * np.exp(
                -0.5 * ((relative_time - 0.42) / 0.10) ** 2
            )

            signal += systolic + reflected

        # Baseline
        signal += 1.0

        # Slow baseline variation
        respiration = 0.025 * np.sin(
            2 * np.pi * 0.2 * self.time
        )

        signal += respiration

        # Sensor noise
        noise = np.random.normal(
            0,
            self.noise_level,
            len(self.time)
        )

        signal += noise

        return signal, beat_times


def analyze_heart_rate(time, signal, fs):

    peaks, properties = find_peaks(
        signal,
        distance=int(fs * 0.5),
        prominence=0.15
    )

    peak_times = time[peaks]

    if len(peak_times) < 2:
        print("Not enough heartbeats detected.")
        return peaks

    intervals = np.diff(peak_times)

    bpm_values = 60 / intervals

    average_bpm = np.mean(bpm_values)
    median_bpm = 60 / np.median(intervals)

    print("\nREALISTIC PPG ANALYSIS")
    print("-" * 40)

    print("Detected peaks:", len(peaks))
    print("Average heart rate:", round(average_bpm, 2), "BPM")
    print("Median-based heart rate:", round(median_bpm, 2), "BPM")

    print(
        "Average beat interval:",
        round(np.mean(intervals), 3),
        "seconds"
    )

    print(
        "Beat interval variation (SD):",
        round(np.std(intervals), 4),
        "seconds"
    )

    return peaks


if __name__ == "__main__":

    simulator = RealisticPPGSimulator(
        sampling_rate=100,
        duration=30,
        heart_rate=72,
        variability=0.025,
        noise_level=0.025
    )

    signal, beat_times = simulator.generate_ppg()

    peaks = analyze_heart_rate(
        simulator.time,
        signal,
        simulator.fs
    )

    plt.figure(figsize=(14, 6))

    plt.plot(
        simulator.time,
        signal,
        label="Simulated realistic PPG"
    )

    plt.scatter(
        simulator.time[peaks],
        signal[peaks],
        color="red",
        marker="x",
        s=60,
        label="Detected peaks"
    )

    plt.title("Realistic PPG - Heartbeat Detection")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Signal amplitude")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
