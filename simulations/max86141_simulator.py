
import numpy as np
import matplotlib.pyplot as plt


class MAX86141Simulator:
    def __init__(self, sampling_rate=100, duration=30, heart_rate=72):
        self.fs = sampling_rate
        self.duration = duration
        self.heart_rate = heart_rate

        self.time = np.arange(
            0, duration, 1 / sampling_rate
        )

    def generate_ppg(self, wavelength):
        """
        Generate a simplified synthetic PPG waveform.
        This is a software test signal, not a physical
        MAX86141 sensor model.
        """

        frequency = self.heart_rate / 60

        # Basic pulse waveform
        pulse = np.sin(
            2 * np.pi * frequency * self.time
        )

        # Add a secondary harmonic to shape the pulse
        pulse += 0.25 * np.sin(
            4 * np.pi * frequency * self.time
        )

        # Channel-specific amplitudes and baselines
        settings = {
            "green": (0.8, 2.0),
            "red": (0.5, 1.5),
            "infrared": (0.7, 1.8)
        }

        amplitude, baseline = settings[wavelength]

        signal = baseline + amplitude * pulse

        # Add sensor noise
        noise = np.random.normal(
            0, 0.035, len(self.time)
        )

        signal += noise

        return signal

    def add_motion_artifact(self, signal):
        """
        Simulate movement-related interference.
        """

        movement = (
            0.25 * np.sin(2 * np.pi * 0.7 * self.time)
            + 0.12 * np.random.normal(
                0, 1, len(self.time)
            )
        )

        return signal + movement

    def plot_signals(self):
        green = self.generate_ppg("green")
        red = self.generate_ppg("red")
        infrared = self.generate_ppg("infrared")

        green_motion = self.add_motion_artifact(green)

        fig, axes = plt.subplots(4, 1, figsize=(13, 10))

        axes[0].plot(self.time, green)
        axes[0].set_title("Green PPG")
        
        axes[1].plot(self.time, red)
        axes[1].set_title("Red PPG")

        axes[2].plot(self.time, infrared)
        axes[2].set_title("Infrared PPG")

        axes[3].plot(
            self.time, green_motion,
            label="With motion artifacts"
        )
        axes[3].plot(
            self.time, green,
            alpha=0.7,
            label="Original"
        )
        axes[3].set_title("Motion Artifact Comparison")
        axes[3].legend()

        for ax in axes:
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Signal amplitude")
            ax.grid(True)

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    simulator = MAX86141Simulator(
        sampling_rate=100,
        duration=30,
        heart_rate=72
    )

    simulator.plot_signals()
