
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt, find_peaks


# =========================================
# 1. CONFIGURATION
# =========================================

CSV_PATH = Path("data/processed/bmi270_simulated.csv")

WINDOW_SECONDS = 1.0

REST_ACCEL_THRESHOLD = 0.06
WALK_ACCEL_THRESHOLD = 0.24

REST_GYRO_THRESHOLD = 5.0
WALK_GYRO_THRESHOLD = 40.0


# =========================================
# 2. LOAD BMI270 DATA
# =========================================

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {CSV_PATH}. Run bmi270_simulator.py first."
    )

df = pd.read_csv(CSV_PATH)

required_columns = [
    "time_s",
    "activity",
    "accel_magnitude_g",
    "dynamic_accel_magnitude_g",
    "gyro_magnitude_dps"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing CSV columns: {missing}")

time = df["time_s"].to_numpy()

if len(time) < 100:
    raise ValueError("Insufficient sensor samples.")

fs = round(
    1 / np.median(np.diff(time))
)

print("\nBMI270 ACTIVITY RECOGNITION")
print("=" * 55)

print("Sampling rate:", fs, "Hz")
print("Total samples:", len(df))


# =========================================
# 3. WINDOW-BASED ACTIVITY CLASSIFICATION
# =========================================

window_samples = int(
    round(fs * WINDOW_SECONDS)
)

results = []

for start in range(
    0,
    len(df),
    window_samples
):

    end = min(
        start + window_samples,
        len(df)
    )

    window = df.iloc[start:end]

    if len(window) < window_samples:
        continue

    dynamic_accel = window[
        "dynamic_accel_magnitude_g"
    ].to_numpy()

    gyro = window[
        "gyro_magnitude_dps"
    ].to_numpy()

    accel_rms = np.sqrt(
        np.mean(dynamic_accel ** 2)
    )

    gyro_rms = np.sqrt(
        np.mean(gyro ** 2)
    )

    # Classification uses sensor features only.
    if (
        accel_rms < REST_ACCEL_THRESHOLD
        and gyro_rms < REST_GYRO_THRESHOLD
    ):
        prediction = "rest"

    elif (
        accel_rms < WALK_ACCEL_THRESHOLD
        and gyro_rms < WALK_GYRO_THRESHOLD
    ):
        prediction = "walking"

    else:
        prediction = "running"

    # Ground truth is used only for validation.
    reference = window["activity"].mode().iloc[0]

    results.append({
        "start": time[start],
        "end": time[end - 1] + 1 / fs,
        "center": (time[start] + time[end - 1]) / 2,
        "accel_rms": accel_rms,
        "gyro_rms": gyro_rms,
        "predicted": prediction,
        "reference": reference
    })

results_df = pd.DataFrame(results)


# =========================================
# 4. VALIDATE ACTIVITY CLASSIFICATION
# =========================================

correct = (
    results_df["predicted"]
    == results_df["reference"]
)

accuracy = 100 * correct.mean()

labels = ["rest", "walking", "running"]

print("\nACTIVITY CLASSIFICATION")
print("-" * 55)

print("Classification accuracy:", round(accuracy, 2), "%")

print("\nConfusion matrix")
print("Rows = actual, columns = predicted")

confusion = pd.crosstab(
    results_df["reference"],
    results_df["predicted"]
).reindex(
    index=labels,
    columns=labels,
    fill_value=0
)

print(confusion)

print("\nPredicted activity duration")

for label in labels:

    duration = np.sum(
        results_df["predicted"] == label
    ) * WINDOW_SECONDS

    print(label, ":", duration, "seconds")


# =========================================
# 5. STEP DETECTION
# =========================================

accel_magnitude = df[
    "accel_magnitude_g"
].to_numpy()

# Remove slow variations and retain
# step-related frequency components.
sos = butter(
    3,
    [0.5, 4.5],
    btype="bandpass",
    fs=fs,
    output="sos"
)

filtered_accel = sosfiltfilt(
    sos,
    accel_magnitude
)

candidate_peaks, properties = find_peaks(
    filtered_accel,
    distance=int(0.30 * fs),
    prominence=0.04
)

accepted_steps = []
rejected_peaks = []

for peak in candidate_peaks:

    timestamp = time[peak]

    index = int(
        timestamp // WINDOW_SECONDS
    )

    if index >= len(results_df):
        rejected_peaks.append(peak)
        continue

    predicted_activity = (
        results_df.iloc[index]["predicted"]
    )

    if predicted_activity in ["walking", "running"]:
        accepted_steps.append(peak)

    else:
        rejected_peaks.append(peak)

accepted_steps = np.array(
    accepted_steps,
    dtype=int
)

rejected_peaks = np.array(
    rejected_peaks,
    dtype=int
)


# =========================================
# 6. STEP COUNT REPORT
# =========================================

walking_steps = sum(
    results_df.iloc[
        min(int(time[p] // WINDOW_SECONDS), len(results_df) - 1)
    ]["predicted"] == "walking"
    for p in accepted_steps
)

running_steps = len(accepted_steps) - walking_steps

print("\nSTEP DETECTION")
print("-" * 55)

print("Candidate peaks:", len(candidate_peaks))
print("Accepted step events:", len(accepted_steps))
print("Rejected peaks in rest windows:", len(rejected_peaks))

print("Walking step events:", walking_steps)
print("Running step events:", running_steps)

walking_duration = np.sum(
    results_df["predicted"] == "walking"
) * WINDOW_SECONDS

running_duration = np.sum(
    results_df["predicted"] == "running"
) * WINDOW_SECONDS

if walking_duration:
    print(
        "Walking cadence:",
        round(walking_steps / walking_duration * 60, 1),
        "steps/min"
    )

if running_duration:
    print(
        "Running cadence:",
        round(running_steps / running_duration * 60, 1),
        "steps/min"
    )


# =========================================
# 7. SAVE ACTIVITY RESULTS
# =========================================

output_path = Path(
    "data/processed/bmi270_activity_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nActivity results saved:", output_path)


# =========================================
# 8. VISUALIZATION
# =========================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(15, 12)
)

# Plot 1: Step detection
axes[0].plot(
    time,
    filtered_accel,
    label="Filtered acceleration magnitude"
)

if len(accepted_steps):

    axes[0].scatter(
        time[accepted_steps],
        filtered_accel[accepted_steps],
        color="green",
        marker="o",
        label="Accepted steps"
    )

if len(rejected_peaks):

    axes[0].scatter(
        time[rejected_peaks],
        filtered_accel[rejected_peaks],
        color="red",
        marker="x",
        label="Rejected peaks"
    )

axes[0].set_title("BMI270 Step Detection")
axes[0].set_ylabel("Filtered acceleration (g)")
axes[0].legend()


# Plot 2: Sensor activity features
axes[1].plot(
    results_df["center"],
    results_df["accel_rms"],
    marker="o",
    label="Dynamic acceleration RMS (g)"
)

axes[1].set_ylabel("Acceleration RMS (g)")

ax2 = axes[1].twinx()

ax2.plot(
    results_df["center"],
    results_df["gyro_rms"],
    marker="s",
    label="Gyroscope RMS (dps)",
    color="orange"
)

ax2.set_ylabel("Gyroscope RMS (dps)")

axes[1].set_title("Activity Recognition Features")

lines1, labels1 = axes[1].get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

axes[1].legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="upper left"
)


# Plot 3: Actual vs predicted activity
activity_numbers = {
    "rest": 0,
    "walking": 1,
    "running": 2
}

predicted_values = [
    activity_numbers[x]
    for x in results_df["predicted"]
]

reference_values = [
    activity_numbers[x]
    for x in results_df["reference"]
]

axes[2].step(
    results_df["center"],
    reference_values,
    where="mid",
    label="Reference activity"
)

axes[2].step(
    results_df["center"],
    predicted_values,
    where="mid",
    linestyle="--",
    label="Predicted activity"
)

axes[2].set_yticks([0, 1, 2])
axes[2].set_yticklabels([
    "Rest",
    "Walking",
    "Running"
])

axes[2].set_title("Activity Classification Comparison")
axes[2].set_xlabel("Time (seconds)")
axes[2].legend()

for ax in axes:
    ax.grid(True)

plt.tight_layout()
plt.show()
