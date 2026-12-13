
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import find_peaks

from realistic_ppg import RealisticPPGSimulator


# =========================================
# 1. CONFIGURATION
# =========================================

FS = 100
DURATION = 30

WINDOW_SECONDS = 5
STEP_SECONDS = 1

np.random.seed(42)
rng = np.random.default_rng(42)


# =========================================
# 2. LOAD BMI270 DATA
# =========================================

input_file = Path(
    "data/processed/bmi270_simulated.csv"
)

if not input_file.exists():
    raise FileNotFoundError(
        "BMI270 CSV not found. Run bmi270_simulator.py first."
    )

bmi = pd.read_csv(input_file)

required_columns = [
    "time_s",
    "activity",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "dynamic_accel_magnitude_g",
    "gyro_magnitude_dps"
]

missing = [
    column for column in required_columns
    if column not in bmi.columns
]

if missing:
    raise ValueError(
        f"Missing BMI270 columns: {missing}"
    )

time = bmi["time_s"].to_numpy()

if len(time) < 2:
    raise ValueError("Insufficient BMI270 samples.")

if not np.allclose(np.diff(time), 1 / FS, atol=1e-6):
    raise ValueError(
        "BMI270 timestamps are not uniformly sampled at 100 Hz."
    )

if not np.all(np.isfinite(bmi[required_columns[2:]].to_numpy(dtype=float))):
    raise ValueError("BMI270 data contains invalid numeric values.")


# =========================================
# 3. GENERATE SYNCHRONIZED PPG
# =========================================

ppg_simulator = RealisticPPGSimulator(
    sampling_rate=FS,
    duration=DURATION,
    heart_rate=72,
    variability=0.025,
    noise_level=0.025
)

ppg_time = ppg_simulator.time

if len(ppg_time) != len(time) or not np.allclose(ppg_time, time):
    raise ValueError(
        "PPG and BMI270 timestamps are not aligned."
    )

clean_ppg, reference_beats = (
    ppg_simulator.generate_ppg()
)


# =========================================
# 4. GENERATE BMI270-CORRELATED
#    MOTION ARTIFACTS
# =========================================

ax = bmi["accel_x_g"].to_numpy()
ay = bmi["accel_y_g"].to_numpy()
az = bmi["accel_z_g"].to_numpy()

gyro_magnitude = bmi[
    "gyro_magnitude_dps"
].to_numpy()

dynamic_accel = bmi[
    "dynamic_accel_magnitude_g"
].to_numpy()

# This is an illustrative optical motion coupling.
# The coefficients are synthetic, not calibrated
# to MAX86141 optical measurements.

optical_motion = (
    0.75 * ax
    + 0.50 * ay
    + 0.45 * (az - 1.0)
)

gyro_factor = np.clip(
    gyro_magnitude / 60.0,
    0,
    1
)

motion_noise = rng.normal(
    0,
    0.008 + 0.035 * gyro_factor,
    len(time)
)

motion_artifact = (
    optical_motion + motion_noise
)

contaminated_ppg = (
    clean_ppg + motion_artifact
)


# =========================================
# 5. QUALITY ASSESSMENT
# =========================================

def assess_quality(
    ppg,
    accel,
    gyro,
    fs
):

    score = 0

    peaks, properties = find_peaks(
        ppg,
        distance=int(fs * 0.35),
        prominence=0.12
    )

    prominences = properties.get(
        "prominences",
        np.array([])
    )

    bpm = None
    interval_cv = None
    prominence_cv = None

    # Pulse presence
    if 3 <= len(peaks) <= 10:
        score += 25

    # Estimated heart rate
    if len(peaks) >= 2:

        intervals = np.diff(peaks) / fs

        median_interval = np.median(intervals)

        bpm = 60 / median_interval

        if 40 <= bpm <= 180:
            score += 25

    else:
        intervals = np.array([])

    # Interval consistency
    if len(intervals) >= 2:

        interval_cv = (
            np.std(intervals)
            / np.mean(intervals)
        )

        if interval_cv <= 0.08:
            score += 25
        elif interval_cv <= 0.15:
            score += 18
        elif interval_cv <= 0.25:
            score += 10

    # Peak prominence consistency
    if len(prominences) >= 3:

        mean_prom = np.mean(prominences)

        if mean_prom > 0:

            prominence_cv = (
                np.std(prominences)
                / mean_prom
            )

            if prominence_cv <= 0.20:
                score += 25
            elif prominence_cv <= 0.35:
                score += 18
            elif prominence_cv <= 0.50:
                score += 10

    # Motion measured independently by BMI270
    accel_rms = np.sqrt(
        np.mean(accel ** 2)
    )

    gyro_rms = np.sqrt(
        np.mean(gyro ** 2)
    )

    motion_penalty = min(
        40.0,
        max(0.0, (accel_rms - 0.04) * 70.0)
        + max(0.0, (gyro_rms - 3.0) * 0.25)
    )

    score = max(
        0.0,
        score - motion_penalty
    )

    if score >= 75:
        quality = "GOOD"
    elif score >= 50:
        quality = "MODERATE"
    else:
        quality = "POOR"

    return {
        "score": score,
        "quality": quality,
        "bpm": bpm,
        "peak_count": len(peaks),
        "accel_rms": accel_rms,
        "gyro_rms": gyro_rms,
        "interval_cv": interval_cv,
        "prominence_cv": prominence_cv
    }


# =========================================
# 6. SYNCHRONIZED WINDOW PROCESSING
# =========================================

window_size = WINDOW_SECONDS * FS
step_size = STEP_SECONDS * FS

results = []

for start in range(
    0,
    len(time) - window_size + 1,
    step_size
):

    end = start + window_size

    result = assess_quality(
        contaminated_ppg[start:end],
        dynamic_accel[start:end],
        gyro_magnitude[start:end],
        FS
    )

    result["start"] = time[start]
    result["end"] = time[end - 1] + 1 / FS
    result["center"] = (
        result["start"] + result["end"]
    ) / 2

    result["reference_activity"] = (
        bmi["activity"].iloc[start:end].mode().iloc[0]
    )

    results.append(result)

report = pd.DataFrame(results)


# =========================================
# 7. TERMINAL REPORT
# =========================================

print("\nINTEGRATED MAX86141 + BMI270")
print("=" * 60)

print("Synchronized samples:", len(time))
print("Sampling rate:", FS, "Hz")
print("Duration:", DURATION, "seconds")

print("\nQUALITY REPORT")
print("-" * 60)

print(
    f"{'Time':<12}"
    f"{'Score':<10}"
    f"{'Quality':<13}"
    f"{'BPM':<10}"
    f"{'Accel RMS':<12}"
    f"{'Gyro RMS':<12}"
)

for _, r in report.iterrows():

    bpm_text = (
        f"{r['bpm']:.1f}"
        if pd.notna(r["bpm"])
        else "N/A"
    )

    print(
        f"{r['start']:>4.0f}-{r['end']:<5.0f}"
        f"{r['score']:<10.1f}"
        f"{r['quality']:<13}"
        f"{bpm_text:<10}"
        f"{r['accel_rms']:<12.3f}"
        f"{r['gyro_rms']:<12.2f}"
    )

print("\nQUALITY SUMMARY")
print("-" * 40)

print("Good:", np.sum(report["quality"] == "GOOD"))
print("Moderate:", np.sum(report["quality"] == "MODERATE"))
print("Poor:", np.sum(report["quality"] == "POOR"))


# =========================================
# 8. EXPORT INTEGRATED DATA
# =========================================

integrated = bmi.copy()

integrated["ppg_green_clean"] = clean_ppg
integrated["ppg_motion_artifact"] = motion_artifact
integrated["ppg_green_contaminated"] = contaminated_ppg

output_dir = Path("data/processed")

integrated_path = (
    output_dir / "integrated_sensor_data.csv"
)

report_path = (
    output_dir / "integrated_quality_report.csv"
)

integrated.to_csv(
    integrated_path,
    index=False
)

report.to_csv(
    report_path,
    index=False
)

print("\nEXPORTED FILES")
print(integrated_path)
print(report_path)


# =========================================
# 9. VISUALIZATION
# =========================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(15, 13)
)

# PPG
axes[0].plot(
    time,
    clean_ppg,
    label="Clean PPG",
    alpha=0.8
)

axes[0].plot(
    time,
    contaminated_ppg,
    label="Motion-contaminated PPG",
    alpha=0.8
)

axes[0].set_title(
    "MAX86141 PPG with BMI270-correlated Motion"
)

axes[0].legend()


# BMI270 movement
axes[1].plot(
    time,
    dynamic_accel,
    label="Dynamic acceleration"
)

axes[1].set_title(
    "BMI270 Dynamic Acceleration"
)

axes[1].legend()


# Quality score
centers = report["center"]
scores = report["score"]

axes[2].plot(
    centers,
    scores,
    marker="o",
    label="PPG quality score"
)

axes[2].axhline(
    75,
    linestyle="--",
    label="Good threshold"
)

axes[2].axhline(
    50,
    linestyle=":",
    label="Moderate threshold"
)

axes[2].set_ylim(0, 105)
axes[2].set_title(
    "Motion-Aware PPG Quality"
)

axes[2].legend()


# Heart-rate estimates
axes[3].plot(
    centers,
    report["bpm"],
    marker="o",
    label="Estimated BPM"
)

axes[3].axhline(
    72,
    linestyle="--",
    label="Simulated reference BPM"
)

axes[3].set_ylim(30, 190)
axes[3].set_title(
    "Heart-Rate Estimates by Window"
)

axes[3].set_xlabel("Time (seconds)")
axes[3].legend()

for ax in axes:
    ax.grid(True)

plt.tight_layout()
plt.show()
