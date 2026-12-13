
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


class BMI270Simulator:

    def __init__(
        self,
        sampling_rate=100,
        duration=30,
        accel_range_g=4,
        gyro_range_dps=500,
        seed=42
    ):

        self.fs = sampling_rate
        self.duration = duration

        self.accel_range_g = accel_range_g
        self.gyro_range_dps = gyro_range_dps

        self.time = np.arange(
            0,
            duration,
            1 / sampling_rate
        )

        self.rng = np.random.default_rng(seed)

    def generate(self):

        n = len(self.time)

        # ---------------------------------
        # Initialize sensor signals
        # ---------------------------------

        accel = np.zeros((n, 3))
        gyro = np.zeros((n, 3))

        # Simplified fixed-orientation model:
        # gravity initially acts along Z.
        accel[:, 2] = 1.0

        activity = np.full(
            n,
            "rest",
            dtype=object
        )

        # ---------------------------------
        # Define activity periods
        # ---------------------------------

        activity_profiles = [
            (6, 12, "walking", 1.8),
            (18, 25, "running", 2.7)
        ]

        for start, end, label, cadence in activity_profiles:

            mask = (
                (self.time >= start)
                & (self.time < end)
            )

            local_time = self.time[mask] - start

            phase = 2 * np.pi * cadence * local_time

            activity[mask] = label

            if label == "walking":

                accel[mask, 0] += (
                    0.10 * np.sin(phase)
                )

                accel[mask, 1] += (
                    0.07 * np.sin(phase + 0.8)
                )

                accel[mask, 2] += (
                    0.18 * np.cos(phase)
                )

                gyro[mask, 0] = (
                    28 * np.sin(phase)
                )

                gyro[mask, 1] = (
                    12 * np.sin(phase + 0.5)
                )

                gyro[mask, 2] = (
                    8 * np.cos(phase)
                )

            elif label == "running":

                accel[mask, 0] += (
                    0.22 * np.sin(phase)
                )

                accel[mask, 1] += (
                    0.16 * np.sin(phase + 0.8)
                )

                accel[mask, 2] += (
                    0.38 * np.cos(phase)
                )

                gyro[mask, 0] = (
                    65 * np.sin(phase)
                )

                gyro[mask, 1] = (
                    30 * np.sin(phase + 0.5)
                )

                gyro[mask, 2] = (
                    18 * np.cos(phase)
                )

        # ---------------------------------
        # Add sensor bias
        # ---------------------------------

        accel_bias = np.array([
            0.005,
            -0.008,
            0.012
        ])

        gyro_bias = np.array([
            0.15,
            -0.10,
            0.08
        ])

        accel += accel_bias
        gyro += gyro_bias

        # ---------------------------------
        # Add sensor noise
        # ---------------------------------

        accel += self.rng.normal(
            0,
            0.012,
            size=(n, 3)
        )

        gyro += self.rng.normal(
            0,
            0.5,
            size=(n, 3)
        )

        # ---------------------------------
        # Simulate 16-bit ADC quantization
        # ---------------------------------

        accel_lsb_per_g = (
            32768 / self.accel_range_g
        )

        gyro_lsb_per_dps = (
            32768 / self.gyro_range_dps
        )

        accel_raw = np.clip(
            np.rint(accel * accel_lsb_per_g),
            -32768,
            32767
        ).astype(np.int16)

        gyro_raw = np.clip(
            np.rint(gyro * gyro_lsb_per_dps),
            -32768,
            32767
        ).astype(np.int16)

        # Convert digital counts back to physical units
        accel_measured = (
            accel_raw.astype(np.float64)
            / accel_lsb_per_g
        )

        gyro_measured = (
            gyro_raw.astype(np.float64)
            / gyro_lsb_per_dps
        )

        return {
            "time": self.time,
            "activity": activity,
            "accel": accel_measured,
            "gyro": gyro_measured,
            "accel_raw": accel_raw,
            "gyro_raw": gyro_raw
        }


def main():

    # ---------------------------------
    # Generate BMI270 data
    # ---------------------------------

    sensor = BMI270Simulator(
        sampling_rate=100,
        duration=30,
        accel_range_g=4,
        gyro_range_dps=500,
        seed=42
    )

    data = sensor.generate()

    time = data["time"]
    accel = data["accel"]
    gyro = data["gyro"]

    activity = data["activity"]

    # ---------------------------------
    # Calculate vector magnitudes
    # ---------------------------------

    accel_magnitude = np.linalg.norm(
        accel,
        axis=1
    )

    gyro_magnitude = np.linalg.norm(
        gyro,
        axis=1
    )

    # Approximate dynamic acceleration.
    # This simplified model assumes gravity
    # remains aligned with the Z axis.
    gravity_reference = np.array([0, 0, 1])

    dynamic_accel = accel - gravity_reference

    dynamic_accel_magnitude = np.linalg.norm(
        dynamic_accel,
        axis=1
    )

    # ---------------------------------
    # Create output CSV
    # ---------------------------------

    df = pd.DataFrame({

        "time_s": time,

        "activity": activity,

        "accel_x_g": accel[:, 0],
        "accel_y_g": accel[:, 1],
        "accel_z_g": accel[:, 2],

        "gyro_x_dps": gyro[:, 0],
        "gyro_y_dps": gyro[:, 1],
        "gyro_z_dps": gyro[:, 2],

        "accel_magnitude_g": accel_magnitude,
        "dynamic_accel_magnitude_g": dynamic_accel_magnitude,
        "gyro_magnitude_dps": gyro_magnitude,

        "accel_x_raw": data["accel_raw"][:, 0],
        "accel_y_raw": data["accel_raw"][:, 1],
        "accel_z_raw": data["accel_raw"][:, 2],

        "gyro_x_raw": data["gyro_raw"][:, 0],
        "gyro_y_raw": data["gyro_raw"][:, 1],
        "gyro_z_raw": data["gyro_raw"][:, 2]
    })

    output_dir = Path("data/processed")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "bmi270_simulated.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    # ---------------------------------
    # Terminal report
    # ---------------------------------

    print("\nBMI270 DIGITAL TWIN")
    print("=" * 45)

    print("Sampling rate:", sensor.fs, "Hz")
    print("Duration:", sensor.duration, "seconds")
    print("Total samples:", len(time))

    print(
        "Accelerometer range:",
        "+/-", sensor.accel_range_g, "g"
    )

    print(
        "Gyroscope range:",
        "+/-", sensor.gyro_range_dps, "dps"
    )

    print("\nACTIVITY DISTRIBUTION")

    for label in np.unique(activity):

        count = np.sum(activity == label)

        print(
            label,
            ":",
            count,
            "samples"
        )

    print("\nSENSOR SIGNAL RANGES")

    for i, axis in enumerate(["X", "Y", "Z"]):

        print(
            f"Accel {axis}:",
            round(np.min(accel[:, i]), 3),
            "to",
            round(np.max(accel[:, i]), 3),
            "g"
        )

        print(
            f"Gyro {axis}:",
            round(np.min(gyro[:, i]), 2),
            "to",
            round(np.max(gyro[:, i]), 2),
            "dps"
        )

    print("\nCSV SAVED TO:", output_file)

    # ---------------------------------
    # Visualize accelerometer
    # ---------------------------------

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 11)
    )

    axes[0].plot(
        time,
        accel[:, 0],
        label="X"
    )

    axes[0].plot(
        time,
        accel[:, 1],
        label="Y"
    )

    axes[0].plot(
        time,
        accel[:, 2],
        label="Z"
    )

    axes[0].set_title(
        "BMI270 Three-Axis Accelerometer"
    )

    axes[0].set_ylabel("Acceleration (g)")
    axes[0].legend()

    # ---------------------------------
    # Visualize gyroscope
    # ---------------------------------

    axes[1].plot(
        time,
        gyro[:, 0],
        label="X"
    )

    axes[1].plot(
        time,
        gyro[:, 1],
        label="Y"
    )

    axes[1].plot(
        time,
        gyro[:, 2],
        label="Z"
    )

    axes[1].set_title(
        "BMI270 Three-Axis Gyroscope"
    )

    axes[1].set_ylabel("Angular velocity (dps)")
    axes[1].legend()

    # ---------------------------------
    # Vector magnitudes
    # ---------------------------------

    axes[2].plot(
        time,
        accel_magnitude,
        label="Acceleration magnitude"
    )

    axes[2].plot(
        time,
        dynamic_accel_magnitude,
        label="Dynamic acceleration magnitude"
    )

    axes[2].set_title(
        "Acceleration Magnitude Analysis"
    )

    axes[2].set_ylabel("Acceleration (g)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].legend()

    for ax in axes:

        ax.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
