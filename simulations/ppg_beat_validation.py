
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt, find_peaks

from realistic_ppg import RealisticPPGSimulator


# =========================================
# 1. CONFIGURATION
# =========================================

FS = 100

INPUT_FILE = Path(
    "data/processed/ppg_motion_cancelled.csv"
)

OUTPUT_FILE = Path(
    "data/processed/ppg_beat_validation.csv"
)

MATCH_TOLERANCE = 0.12


# =========================================
# 2. LOAD DATA
# =========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Run ppg_motion_cancellation.py first."
    )

df = pd.read_csv(INPUT_FILE)

required = [
    "time_s",
    "ppg_green_clean",
    "ppg_green_contaminated",
    "ppg_green_corrected"
]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

time = df["time_s"].to_numpy()

if len(time) < 2 or not np.allclose(
    np.diff(time), 1 / FS, atol=1e-6
):
    raise ValueError("Unexpected sampling rate or timestamps.")


# =========================================
# 3. RECREATE SYNTHETIC REFERENCE BEAT TIMES
# =========================================

# The integration simulator was initialized
# with NumPy seed 42. Recreate its beat schedule.

np.random.seed(42)

reference_simulator = RealisticPPGSimulator(
    sampling_rate=FS,
    duration=len(time) / FS,
    heart_rate=72,
    variability=0.025,
    noise_level=0.025
)

_, beat_times = reference_simulator.generate_ppg()

# Our synthetic pulse's systolic peak is
# centred approximately 180 ms after each beat.
reference_peak_times = beat_times + 0.18

reference_peak_times = reference_peak_times[
    reference_peak_times < time[-1]
]


# =========================================
# 4. FILTER AND DETECT BEATS
# =========================================

sos = butter(
    3,
    [0.5, 4.0],
    btype="bandpass",
    fs=FS,
    output="sos"
)


def detect_beats(signal):

    filtered = sosfiltfilt(sos, signal)

    peaks, properties = find_peaks(
        filtered,
        distance=int(0.40 * FS),
        prominence=0.15
    )

    return filtered, peaks


signals = {
    "Clean": df["ppg_green_clean"].to_numpy(),
    "Contaminated": df["ppg_green_contaminated"].to_numpy(),
    "Corrected": df["ppg_green_corrected"].to_numpy()
}

detected = {}

for name, signal in signals.items():

    filtered, peaks = detect_beats(signal)

    detected[name] = {
        "filtered": filtered,
        "peaks": peaks,
        "peak_times": time[peaks]
    }


# =========================================
# 5. MATCH DETECTED BEATS TO REFERENCE
# =========================================

def match_beats(reference, detected, tolerance):

    # One detected peak can match only one
    # reference beat, and vice versa.

    available = set(range(len(detected)))

    matched_errors = []

    for reference_time in reference:

        if not available:
            break

        candidates = np.array(sorted(available))

        differences = np.abs(
            detected[candidates] - reference_time
        )

        nearest_position = np.argmin(differences)
        nearest_index = candidates[nearest_position]

        error = detected[nearest_index] - reference_time

        if abs(error) <= tolerance:

            matched_errors.append(error)
            available.remove(nearest_index)

    true_positive = len(matched_errors)

    false_positive = len(detected) - true_positive

    false_negative = len(reference) - true_positive

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    timing_mae = (
        np.mean(np.abs(matched_errors))
        if matched_errors
        else np.nan
    )

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "timing_mae_s": timing_mae
    }


# =========================================
# 6. HEART RATE CALCULATION
# =========================================

def estimate_heart_rate(peak_times):

    if len(peak_times) < 2:
        return np.nan, np.nan

    intervals = np.diff(peak_times)

    average_bpm = 60 / np.mean(intervals)

    median_bpm = 60 / np.median(intervals)

    return average_bpm, median_bpm


# =========================================
# 7. GENERATE VALIDATION REPORT
# =========================================

print("\nHEARTBEAT VALIDATION")
print("=" * 70)

print(
    f"{'Signal':<16}"
    f"{'Detected':<11}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<10}"
    f"{'Timing MAE':<12}"
)

report_rows = []

for name in ["Clean", "Contaminated", "Corrected"]:

    result = match_beats(
        reference_peak_times,
        detected[name]["peak_times"],
        MATCH_TOLERANCE
    )

    avg_bpm, median_bpm = estimate_heart_rate(
        detected[name]["peak_times"]
    )

    row = {
        "signal": name,
        **result,
        "detected_beats": len(
            detected[name]["peak_times"]
        ),
        "average_bpm": avg_bpm,
        "median_bpm": median_bpm
    }

    report_rows.append(row)

    print(
        f"{name:<16}"
        f"{row['detected_beats']:<11}"
        f"{result['precision'] * 100:<12.2f}"
        f"{result['recall'] * 100:<12.2f}"
        f"{result['f1'] * 100:<10.2f}"
        f"{result['timing_mae_s']:<12.4f}"
    )

report = pd.DataFrame(report_rows)


# =========================================
# 8. HEART RATE SUMMARY
# =========================================

print("\nHEART RATE SUMMARY")
print("-" * 50)

print("Reference average heart rate: 72 BPM")

for _, row in report.iterrows():

    print(
        row["signal"],
        ":",
        round(row["average_bpm"], 2),
        "BPM"
    )

    print(
        "  Median interval estimate:",
        round(row["median_bpm"], 2),
        "BPM"
    )


# =========================================
# 9. SAVE REPORT
# =========================================

report.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nValidation report saved:")
print(OUTPUT_FILE)


# =========================================
# 10. VISUALIZE RESULTS
# =========================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(15, 11)
)

for ax, name in zip(
    axes,
    ["Clean", "Contaminated", "Corrected"]
):

    filtered = detected[name]["filtered"]
    peaks = detected[name]["peaks"]

    ax.plot(
        time,
        filtered,
        label=f"{name} PPG"
    )

    ax.scatter(
        time[peaks],
        filtered[peaks],
        marker="x",
        color="red",
        label="Detected beats"
    )

    for reference_time in reference_peak_times:

        ax.axvline(
            reference_time,
            alpha=0.12,
            color="green"
        )

    ax.set_title(
        f"{name} PPG - Heartbeat Validation"
    )

    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True)

axes[-1].set_xlabel("Time (seconds)")

plt.tight_layout()
plt.show()
