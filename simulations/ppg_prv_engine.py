
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import median_filter

from realistic_ppg import RealisticPPGSimulator


# =========================================
# 1. CONFIGURATION
# =========================================

FS = 100
MATCH_TOLERANCE = 0.12

INPUT_FILE = Path(
    "data/processed/ppg_motion_cancelled.csv"
)

OUTPUT_FILE = Path(
    "data/processed/ppg_prv_report.csv"
)

# Exploratory interval-screening parameters.
MIN_PPI_MS = 300
MAX_PPI_MS = 2000
MIN_OUTLIER_DEVIATION_MS = 80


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
    column for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

time = df["time_s"].to_numpy()

if len(time) < 2:
    raise ValueError("Insufficient signal samples.")

if not np.allclose(
    np.diff(time),
    1 / FS,
    atol=1e-6
):
    raise ValueError(
        "Input signal is not uniformly sampled at 100 Hz."
    )


# =========================================
# 3. RECREATE SYNTHETIC REFERENCE
# =========================================

# The integrated simulator used NumPy seed 42.
# Recreate its heartbeat timing independently.

np.random.seed(42)

simulator = RealisticPPGSimulator(
    sampling_rate=FS,
    duration=len(time) / FS,
    heart_rate=72,
    variability=0.025,
    noise_level=0.025
)

reference_beats = simulator.generate_beat_times()

# The main systolic peak is centred 180 ms
# after the beginning of each synthetic beat.

reference_peak_times = reference_beats + 0.18

reference_peak_times = reference_peak_times[
    reference_peak_times < time[-1]
]


# =========================================
# 4. DETECT PPG PEAKS
# =========================================

sos = butter(
    3,
    [0.5, 4.0],
    btype="bandpass",
    fs=FS,
    output="sos"
)


def detect_beats(signal):

    filtered = sosfiltfilt(
        sos,
        signal
    )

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

    available = set(range(len(detected)))

    matched = {}

    for ref_index, reference_time in enumerate(reference):

        if not available:
            break

        candidates = np.array(
            sorted(available),
            dtype=int
        )

        differences = np.abs(
            detected[candidates] - reference_time
        )

        nearest_position = np.argmin(differences)

        nearest_index = candidates[nearest_position]

        if differences[nearest_position] <= tolerance:

            matched[ref_index] = detected[nearest_index]

            available.remove(nearest_index)

    tp = len(matched)
    fp = len(detected) - tp
    fn = len(reference) - tp

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    return {
        "matched": matched,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# =========================================
# 6. FLAG SUSPICIOUS PPI INTERVALS
# =========================================

def flag_interval_artifacts(intervals_ms):

    intervals_ms = np.asarray(
        intervals_ms,
        dtype=float
    )

    if len(intervals_ms) == 0:
        return np.array([], dtype=bool)

    flags = np.zeros(
        len(intervals_ms),
        dtype=bool
    )

    # Broad interval plausibility limits
    flags |= (
        (intervals_ms < MIN_PPI_MS)
        | (intervals_ms > MAX_PPI_MS)
    )

    # Robust local baseline. The median is less
    # affected by isolated short or long intervals.
    local_baseline = median_filter(
        intervals_ms,
        size=7,
        mode="nearest"
    )

    # Compare each interval with its local baseline.
    ratio = intervals_ms / np.maximum(
        local_baseline,
        1.0
    )

    # Flag possible missed or additional beats.
    flags |= (
        (ratio < 0.75)
        | (ratio > 1.25)
    )

    return flags


# =========================================
# 7. CALCULATE PRV METRICS
# =========================================

def calculate_prv(intervals_ms, flags=None):

    intervals_ms = np.asarray(
        intervals_ms,
        dtype=float
    )

    if flags is None:

        flags = np.zeros(
            len(intervals_ms),
            dtype=bool
        )

    valid = ~flags

    valid_intervals = intervals_ms[valid]

    result = {
        "total_intervals": len(intervals_ms),
        "valid_intervals": len(valid_intervals),
        "flagged_intervals": int(np.sum(flags)),
        "mean_ppi_ms": np.nan,
        "median_bpm": np.nan,
        "sdnn_ms": np.nan,
        "rmssd_ms": np.nan,
        "pnn50_percent": np.nan
    }

    if len(valid_intervals) == 0:
        return result

    # Mean pulse-to-pulse interval
    result["mean_ppi_ms"] = np.mean(
        valid_intervals
    )

    # Median pulse rate
    result["median_bpm"] = (
        60000 / np.median(valid_intervals)
    )

    # SDNN: standard deviation of valid PPI values
    if len(valid_intervals) >= 2:

        result["sdnn_ms"] = np.std(
            valid_intervals,
            ddof=1
        )

    # RMSSD and pNN50 must use successive
    # original intervals, not intervals separated
    # by removed outliers.

    if len(intervals_ms) >= 2:

        differences = np.diff(intervals_ms)

        valid_pairs = (
            valid[:-1] & valid[1:]
        )

        consecutive_differences = differences[
            valid_pairs
        ]

        if len(consecutive_differences):

            result["rmssd_ms"] = np.sqrt(
                np.mean(
                    consecutive_differences ** 2
                )
            )

            result["pnn50_percent"] = (
                np.mean(
                    np.abs(consecutive_differences) > 50
                ) * 100
            )

    return result


# =========================================
# 8. PROCESS EACH SIGNAL
# =========================================

summary_rows = []
interval_records = []

for name in ["Clean", "Contaminated", "Corrected"]:

    detected_times = detected[name]["peak_times"]

    matching = match_beats(
        reference_peak_times,
        detected_times,
        MATCH_TOLERANCE
    )

    # Raw intervals from every detected peak.
    raw_intervals = (
        np.diff(detected_times) * 1000
    )

    flags = flag_interval_artifacts(
        raw_intervals
    )

    raw_metrics = calculate_prv(
        raw_intervals
    )

    screened_metrics = calculate_prv(
        raw_intervals,
        flags
    )

    row = {
        "signal": name,
        "detected_beats": len(detected_times),
        "true_positive": matching["tp"],
        "false_positive": matching["fp"],
        "false_negative": matching["fn"],
        "precision_percent": matching["precision"] * 100,
        "recall_percent": matching["recall"] * 100,
        "f1_percent": matching["f1"] * 100,
        "raw_rmssd_ms": raw_metrics["rmssd_ms"],
        "screened_rmssd_ms": screened_metrics["rmssd_ms"],
        "raw_sdnn_ms": raw_metrics["sdnn_ms"],
        "screened_sdnn_ms": screened_metrics["sdnn_ms"],
        "screened_pnn50_percent": screened_metrics["pnn50_percent"],
        "flagged_intervals": screened_metrics["flagged_intervals"],
        "median_bpm": screened_metrics["median_bpm"]
    }

    summary_rows.append(row)

    for i, interval in enumerate(raw_intervals):

        interval_records.append({
            "signal": name,
            "interval_number": i + 1,
            "ppi_ms": interval,
            "artifact_flag": bool(flags[i])
        })


# =========================================
# 9. TRUE REFERENCE PRV
# =========================================

reference_intervals = (
    np.diff(reference_peak_times) * 1000
)

reference_metrics = calculate_prv(
    reference_intervals
)

summary_rows.append({
    "signal": "Reference",
    "detected_beats": len(reference_peak_times),
    "true_positive": len(reference_peak_times),
    "false_positive": 0,
    "false_negative": 0,
    "precision_percent": 100.0,
    "recall_percent": 100.0,
    "f1_percent": 100.0,
    "raw_rmssd_ms": reference_metrics["rmssd_ms"],
    "screened_rmssd_ms": reference_metrics["rmssd_ms"],
    "raw_sdnn_ms": reference_metrics["sdnn_ms"],
    "screened_sdnn_ms": reference_metrics["sdnn_ms"],
    "screened_pnn50_percent": reference_metrics["pnn50_percent"],
    "flagged_intervals": 0,
    "median_bpm": reference_metrics["median_bpm"]
})


# =========================================
# 10. REPORT
# =========================================

report = pd.DataFrame(summary_rows)

print("\nPPG-BASED PRV ANALYSIS")
print("=" * 100)

for _, r in report.iterrows():

    print("\nSIGNAL:", r["signal"])
    print("-" * 50)

    print("Detected beats:", r["detected_beats"])
    print("Precision:", round(r["precision_percent"], 2), "%")
    print("Recall:", round(r["recall_percent"], 2), "%")
    print("F1:", round(r["f1_percent"], 2), "%")

    print(
        "Flagged intervals:",
        r["flagged_intervals"]
    )

    print(
        "Median pulse rate:",
        round(r["median_bpm"], 2),
        "BPM"
        if pd.notna(r["median_bpm"])
        else "N/A"
    )

    print(
        "Screened SDNN:",
        round(r["screened_sdnn_ms"], 2),
        "ms"
        if pd.notna(r["screened_sdnn_ms"])
        else "N/A"
    )

    print(
        "Screened RMSSD:",
        round(r["screened_rmssd_ms"], 2),
        "ms"
        if pd.notna(r["screened_rmssd_ms"])
        else "N/A"
    )

    print(
        "Screened pNN50:",
        round(r["screened_pnn50_percent"], 2),
        "%"
        if pd.notna(r["screened_pnn50_percent"])
        else "N/A"
    )


# =========================================
# 11. EXPORT REPORTS
# =========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

report.to_csv(
    OUTPUT_FILE,
    index=False
)

interval_df = pd.DataFrame(
    interval_records
)

interval_df.to_csv(
    "data/processed/ppg_prv_intervals.csv",
    index=False
)

print("\nEXPORTS COMPLETED")
print(OUTPUT_FILE)
print("data/processed/ppg_prv_intervals.csv")


# =========================================
# 12. VISUALIZATION
# =========================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(14, 12)
)

# PPI values over time
for name in ["Clean", "Contaminated", "Corrected"]:

    records = interval_df[
        interval_df["signal"] == name
    ]

    valid_records = records[
        ~records["artifact_flag"]
    ]

    flagged_records = records[
        records["artifact_flag"]
    ]

    axes[0].plot(
        valid_records["interval_number"],
        valid_records["ppi_ms"],
        marker="o",
        label=f"{name} valid intervals"
    )

    if len(flagged_records):

        axes[0].scatter(
            flagged_records["interval_number"],
            flagged_records["ppi_ms"],
            marker="x",
            s=65
        )

axes[0].set_title(
    "Pulse-to-Pulse Intervals and Flagged Artifacts"
)

axes[0].set_ylabel("PPI (ms)")
axes[0].legend()


# SDNN comparison
names = report["signal"].to_numpy()

sdnn = report[
    "screened_sdnn_ms"
].to_numpy()

axes[1].bar(
    names,
    sdnn
)

axes[1].set_title(
    "Screened PRV SDNN Comparison"
)

axes[1].set_ylabel("SDNN (ms)")


# RMSSD comparison
rmssd = report[
    "screened_rmssd_ms"
].to_numpy()

axes[2].bar(
    names,
    rmssd
)

axes[2].set_title(
    "Screened PRV RMSSD Comparison"
)

axes[2].set_ylabel("RMSSD (ms)")
axes[2].set_xlabel("Signal")

for ax in axes:
    ax.grid(True, axis="y")

plt.tight_layout()
plt.show()
