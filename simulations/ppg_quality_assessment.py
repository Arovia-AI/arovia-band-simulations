
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from realistic_ppg import RealisticPPGSimulator


# =========================================
# 1. CONFIGURATION
# =========================================

np.random.seed(42)

FS = 100
DURATION = 30

WINDOW_SECONDS = 5
STEP_SECONDS = 1

MOTION_THRESHOLD = 0.15


# =========================================
# 2. GENERATE CLEAN PPG
# =========================================

simulator = RealisticPPGSimulator(
    sampling_rate=FS,
    duration=DURATION,
    heart_rate=72,
    variability=0.025,
    noise_level=0.025
)

time = simulator.time

clean_ppg, reference_beats = simulator.generate_ppg()


# =========================================
# 3. GENERATE MOTION ARTIFACTS
# =========================================

rng = np.random.default_rng(42)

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

# Simplified accelerometer movement proxy
acceleration = (
    0.02 * rng.normal(0, 1, len(time))
    + np.abs(movement) * 2
)


# =========================================
# 4. QUALITY ASSESSMENT FUNCTION
# =========================================

def assess_ppg_quality(
    signal,
    movement_signal,
    sampling_rate
):

    score = 0

    peaks, properties = find_peaks(
        signal,
        distance=int(sampling_rate * 0.45),
        prominence=0.12
    )

    prominences = properties.get(
        "prominences", np.array([])
    )

    # Feature 1: Pulse presence (25 points)
    if 3 <= len(peaks) <= 10:
        score += 25

    # Feature 2: Plausible heart rate (25 points)
    bpm = None
    intervals = np.array([])

    if len(peaks) >= 2:

        intervals = np.diff(peaks) / sampling_rate

        median_interval = np.median(intervals)

        bpm = 60 / median_interval

        if 40 <= bpm <= 180:
            score += 25

    # Feature 3: Beat interval consistency (25 points)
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

    else:
        interval_cv = None

    # Feature 4: Peak prominence consistency (25 points)
    if len(prominences) >= 3:

        mean_prominence = np.mean(prominences)

        prominence_cv = (
            np.std(prominences)
            / mean_prominence
            if mean_prominence > 0
            else 1.0
        )

        if prominence_cv <= 0.20:
            score += 25
        elif prominence_cv <= 0.35:
            score += 18
        elif prominence_cv <= 0.50:
            score += 10

    else:
        prominence_cv = None

    # Motion is a confidence penalty, not
    # an automatic rejection criterion.
    motion_rms = np.sqrt(
        np.mean(movement_signal ** 2)
    )

    # Stronger motion-aware confidence penalty
    motion_penalty = min(
        35.0,
        max(0.0, (motion_rms - 0.05) * 70.0)
    )

    score = max(
        0.0,
        score - motion_penalty
    )

    # Classification
    if score >= 75:
        quality = "GOOD"

    elif score >= 50:
        quality = "MODERATE"

    else:
        quality = "POOR"

    return {
        "score": round(score, 2),
        "quality": quality,
        "bpm": bpm,
        "peaks": len(peaks),
        "motion_rms": motion_rms,
        "interval_cv": interval_cv,
        "prominence_cv": prominence_cv
    }


# =========================================
# 5. SLIDING WINDOW ANALYSIS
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

    ppg_window = noisy_ppg[start:end]
    motion_window = acceleration[start:end]

    result = assess_ppg_quality(
        ppg_window,
        motion_window,
        FS
    )

    result["start"] = start / FS
    result["end"] = end / FS
    result["center"] = (
        result["start"] + result["end"]
    ) / 2

    results.append(result)


# =========================================
# 6. PRINT RESULTS
# =========================================

print("\nPPG SIGNAL QUALITY ASSESSMENT")
print("=" * 65)

print(
    f"{'Time':<12}"
    f"{'Score':<12}"
    f"{'Quality':<14}"
    f"{'BPM':<12}"
    f"{'Peaks':<8}"
    f"{'Motion RMS':<12}"
)

print("-" * 65)

for r in results:

    bpm_text = (
        f"{r['bpm']:.1f}"
        if r["bpm"] is not None
        else "N/A"
    )

    print(
        f"{r['start']:>4.0f}-{r['end']:<5.0f}"
        f"{r['score']:<12.1f}"
        f"{r['quality']:<14}"
        f"{bpm_text:<12}"
        f"{r['peaks']:<8}"
        f"{r['motion_rms']:<12.3f}"
    )


# Only use windows classified as GOOD
good_bpm = [
    r["bpm"]
    for r in results
    if r["quality"] == "GOOD"
    and r["bpm"] is not None
]

print("\nSUMMARY")
print("-" * 40)

print("Total windows:", len(results))
print(
    "Good windows:",
    sum(r["quality"] == "GOOD" for r in results)
)
print(
    "Moderate windows:",
    sum(r["quality"] == "MODERATE" for r in results)
)
print(
    "Poor windows:",
    sum(r["quality"] == "POOR" for r in results)
)

if good_bpm:
    print(
        "Average BPM from good windows:",
        round(np.mean(good_bpm), 2)
    )
else:
    print("No sufficiently good windows for BPM reporting.")


# =========================================
# 7. VISUALIZATION
# =========================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 11)
)

quality_colors = {
    "GOOD": "green",
    "MODERATE": "orange",
    "POOR": "red"
}

# PPG and quality classifications
axes[0].plot(
    time,
    noisy_ppg,
    linewidth=0.8,
    label="Motion-contaminated PPG"
)

for r in results:

    axes[0].axvspan(
        r["start"],
        r["end"],
        color=quality_colors[r["quality"]],
        alpha=0.10
    )

axes[0].set_title(
    "PPG Signal with Quality Classification"
)

axes[0].set_ylabel("Amplitude")
axes[0].legend()


# Quality score over time
centers = [r["center"] for r in results]
scores = [r["score"] for r in results]

axes[1].plot(
    centers,
    scores,
    marker="o"
)

axes[1].axhline(
    75,
    linestyle="--",
    label="Good threshold"
)

axes[1].axhline(
    50,
    linestyle=":",
    label="Moderate threshold"
)

axes[1].set_ylim(0, 105)
axes[1].set_title("PPG Signal Quality Score")
axes[1].set_ylabel("Score (0-100)")
axes[1].legend()


# Movement intensity
axes[2].plot(
    time,
    acceleration,
    label="Movement intensity"
)

axes[2].axhline(
    MOTION_THRESHOLD,
    linestyle="--",
    label="Motion threshold"
)

axes[2].set_title("Movement Signal")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("Amplitude")
axes[2].legend()

for ax in axes:
    ax.grid(True)

plt.tight_layout()
plt.show()
