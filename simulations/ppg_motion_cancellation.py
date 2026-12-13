
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# =========================================
# 1. CONFIGURATION
# =========================================

INPUT_FILE = Path(
    "data/processed/integrated_sensor_data.csv"
)

OUTPUT_FILE = Path(
    "data/processed/ppg_motion_cancelled.csv"
)

FS = 100

# NLMS adaptation rate
MU = 0.01

# Avoid adapting when there is almost no movement
MOTION_UPDATE_THRESHOLD = 0.05

EPSILON = 1e-8


# =========================================
# 2. LOAD INTEGRATED SENSOR DATA
# =========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Run integrated_sensor_fusion.py first."
    )

df = pd.read_csv(INPUT_FILE)

required = [
    "time_s",
    "activity",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "ppg_green_clean",
    "ppg_green_contaminated"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

time = df["time_s"].to_numpy()

if len(time) < 2:
    raise ValueError("Insufficient data.")

if not np.allclose(
    np.diff(time),
    1 / FS,
    atol=1e-6
):
    raise ValueError("Unexpected sampling interval.")

clean_ppg = df[
    "ppg_green_clean"
].to_numpy()

contaminated_ppg = df[
    "ppg_green_contaminated"
].to_numpy()

activity = df[
    "activity"
].to_numpy()


# =========================================
# 3. BUILD ACCELEROMETER REFERENCES
# =========================================

# These three channels are the only inputs
# to the adaptive cancellation algorithm.

references = np.column_stack([
    df["accel_x_g"].to_numpy(),
    df["accel_y_g"].to_numpy(),
    df["accel_z_g"].to_numpy() - 1.0
])

# Remove small static offsets.
reference_baseline = np.median(
    references,
    axis=0
)

references = references - reference_baseline


# =========================================
# 4. NORMALIZED LMS FILTER
# =========================================

def nlms_motion_cancellation(
    ppg,
    reference,
    mu=0.01,
    update_threshold=0.05
):

    sample_count = len(ppg)
    channel_count = reference.shape[1]

    weights = np.zeros(channel_count)

    artifact_estimate = np.zeros(sample_count)
    corrected_signal = np.zeros(sample_count)

    for i in range(sample_count):

        x = reference[i]

        # Estimate motion interference
        estimated_artifact = np.dot(weights, x)

        artifact_estimate[i] = estimated_artifact

        # Subtract estimated interference
        error = ppg[i] - estimated_artifact

        corrected_signal[i] = error

        # Update weights only when sufficient
        # accelerometer movement is present.
        reference_power = np.dot(x, x)

        if np.sqrt(reference_power) > update_threshold:

            weights += (
                mu
                * error
                * x
                / (reference_power + EPSILON)
            )

    return (
        corrected_signal,
        artifact_estimate,
        weights
    )


corrected_ppg, estimated_motion, final_weights = (
    nlms_motion_cancellation(
        contaminated_ppg,
        references,
        mu=MU,
        update_threshold=MOTION_UPDATE_THRESHOLD
    )
)


# =========================================
# 5. BENCHMARK AGAINST KNOWN CLEAN SIGNAL
# =========================================

def calculate_rmse(reference, measured):

    return np.sqrt(
        np.mean((reference - measured) ** 2)
    )


raw_rmse = calculate_rmse(
    clean_ppg,
    contaminated_ppg
)

corrected_rmse = calculate_rmse(
    clean_ppg,
    corrected_ppg
)

if raw_rmse > 0:

    improvement = (
        (raw_rmse - corrected_rmse)
        / raw_rmse
    ) * 100

else:
    improvement = 0


print("\nADAPTIVE PPG MOTION CANCELLATION")
print("=" * 55)

print("Sampling rate:", FS, "Hz")
print("NLMS learning rate:", MU)

print("\nEstimated adaptive filter weights:")

for name, weight in zip(
    ["Accelerometer X", "Accelerometer Y", "Accelerometer Z"],
    final_weights
):
    print(name, ":", round(weight, 4))

print("\nOVERALL ERROR")
print("-" * 40)

print("Before cancellation RMSE:", round(raw_rmse, 5))
print("After cancellation RMSE:", round(corrected_rmse, 5))

print(
    "RMSE improvement:",
    round(improvement, 2),
    "%"
)


# =========================================
# 6. ACTIVITY-WISE BENCHMARK
# =========================================

print("\nACTIVITY-WISE VALIDATION")
print("-" * 55)

for label in ["rest", "walking", "running"]:

    mask = activity == label

    if not np.any(mask):
        continue

    before = calculate_rmse(
        clean_ppg[mask],
        contaminated_ppg[mask]
    )

    after = calculate_rmse(
        clean_ppg[mask],
        corrected_ppg[mask]
    )

    print("\nActivity:", label)
    print("Before:", round(before, 5))
    print("After:", round(after, 5))

    if before > 0:

        print(
            "Improvement:",
            round((before - after) / before * 100, 2),
            "%"
        )


# =========================================
# 7. EXPORT CORRECTED DATA
# =========================================

output_df = df.copy()

output_df["ppg_motion_estimate"] = estimated_motion

output_df["ppg_green_corrected"] = corrected_ppg

output_df["ppg_raw_error"] = (
    contaminated_ppg - clean_ppg
)

output_df["ppg_corrected_error"] = (
    corrected_ppg - clean_ppg
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nCorrected data exported:")
print(OUTPUT_FILE)


# =========================================
# 8. VISUALIZATION
# =========================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(15, 11)
)

# Original versus corrected PPG
axes[0].plot(
    time,
    clean_ppg,
    label="Clean reference PPG",
    linewidth=1.2
)

axes[0].plot(
    time,
    contaminated_ppg,
    label="Contaminated PPG",
    alpha=0.55
)

axes[0].plot(
    time,
    corrected_ppg,
    label="NLMS corrected PPG",
    alpha=0.85
)

axes[0].set_title(
    "Adaptive Motion Artifact Cancellation"
)

axes[0].legend()


# Estimated artifact
axes[1].plot(
    time,
    estimated_motion,
    label="Estimated motion artifact"
)

axes[1].set_title(
    "Accelerometer-Based Artifact Estimate"
)

axes[1].legend()


# Residual error
axes[2].plot(
    time,
    contaminated_ppg - clean_ppg,
    label="Original error",
    alpha=0.7
)

axes[2].plot(
    time,
    corrected_ppg - clean_ppg,
    label="Corrected error",
    alpha=0.8
)

axes[2].set_title(
    "Error Before and After Cancellation"
)

axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("Error amplitude")
axes[2].legend()

for ax in axes:
    ax.grid(True)

plt.tight_layout()
plt.show()
