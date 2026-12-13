# Fitness Band Virtual Prototype

## About the project

This project is a software-based prototype of a fitness band.

The aim is to test how sensor data could be collected and processed before building the actual hardware. At this stage, the sensor readings are simulated using Python. No physical fitness band or sensor board has been tested yet.

The current work mainly focuses on:

- Movement and activity recognition using simulated BMI270 data
- Simulated MAX86141 PPG signals
- Detecting movement-related noise in PPG
- Trying motion artifact cancellation using an adaptive NLMS filter
- Detecting heartbeats
- Calculating pulse-to-pulse intervals and PRV-related metrics
- Checking signal quality and rejecting suspicious intervals

## Current status

The following parts have been implemented and tested with generated data.

| Module | Current work |
|---|---|
| BMI270 activity engine | Rest, walking and running classification |
| Step detection | Candidate peak detection and rejection of peaks during rest |
| MAX86141 PPG simulation | Clean and movement-contaminated pulse signals |
| Sensor fusion | PPG and BMI270 data aligned on a common timeline |
| PPG quality | Window-based quality scoring |
| Motion cancellation | NLMS adaptive filtering using accelerometer references |
| Beat validation | Peak detection compared with simulated reference beats |
| PRV analysis | Pulse-to-pulse intervals, artifact flags, SDNN and RMSSD |

**Important:** The current results are from simulated signals. They are useful for checking the code and testing ideas, but they do not prove real-world sensor accuracy or medical validity.

## Current test results

These are the results from the current simulation runs.

### BMI270 activity test

- Sampling rate: 100 Hz
- Duration: 30 seconds
- Total samples: 3000
- Generated activity: 17 seconds rest, 6 seconds walking and 7 seconds running
- Classification accuracy on this generated test: 100%
- Accepted step events: 30
- Walking cadence: 110 steps/min
- Running cadence: 162.9 steps/min

### PPG motion cancellation test

- NLMS learning rate: 0.01
- RMSE before cancellation: 0.12056
- RMSE after cancellation: 0.06216
- Overall RMSE improvement: 48.44%
- Walking improvement: 62.77%
- Running improvement: 46.86%
- Rest improvement: 3.69%

### Heartbeat detection test

| Signal | Detected beats | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Clean | 36 | 100% | 100% | 100% |
| Contaminated | 37 | 91.89% | 94.44% | 93.15% |
| Corrected | 36 | 100% | 100% | 100% |

### PRV test

| Signal | Screened SDNN | Screened RMSSD | Flagged intervals |
|---|---:|---:|---:|
| Clean | 24.79 ms | 34.94 ms | 0 |
| Contaminated | 46.42 ms | 47.13 ms | 4 |
| Corrected | 26.34 ms | 38.35 ms | 0 |
| Reference | 23.30 ms | 32.22 ms | 0 |

These values should be treated as simulation results only. PPG-derived PRV is not the same as ECG-derived HRV.

## Software and setup

The project has been run with:

- Python 3.11.9
- VS Code
- NumPy
- SciPy
- Pandas
- Matplotlib
- Plotly
- pytest
- Jupyter / ipykernel

### Setup on Windows PowerShell

Clone or copy the project folder, then open PowerShell inside the project directory.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the Python packages:

```powershell
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib plotly jupyter ipykernel pytest
```

If PowerShell blocks activation, use the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy scipy pandas matplotlib plotly jupyter ipykernel pytest
```

## Running the current simulations

Run these commands from the project root directory.

```powershell
python simulations\bmi270_activity_engine.py
```

```powershell
python simulations\integrated_sensor_fusion.py
```

```powershell
python simulations\ppg_motion_cancellation.py
```

```powershell
python simulations\ppg_beat_validation.py
```

```powershell
python simulations\ppg_prv_engine.py
```

The scripts generate graphs in the run output and save processed CSV files under `data\processed`.

## Important output files

| File | What it contains |
|---|---|
| `data/processed/bmi270_activity_results.csv` | Activity classification results |
| `data/processed/integrated_sensor_data.csv` | Synchronized simulated sensor data |
| `data/processed/integrated_quality_report.csv` | PPG quality and activity-related window results |
| `data/processed/ppg_motion_cancelled.csv` | PPG data after motion cancellation |
| `data/processed/ppg_beat_validation.csv` | Heartbeat detection validation metrics |
| `data/processed/ppg_prv_report.csv` | PRV summary metrics |
| `data/processed/ppg_prv_intervals.csv` | Pulse-to-pulse intervals and artifact flags |

## What the graphs show

- **Activity and step detection:** shows the simulated movement signal, accepted step peaks, rejected peaks and predicted activity.
- **Integrated PPG and BMI270:** compares clean and contaminated PPG, movement intensity, PPG quality scores and estimated heart rate.
- **Motion cancellation:** compares clean, contaminated and corrected PPG, along with the estimated motion artifact and error before and after filtering.
- **Heartbeat validation:** marks the detected beats on clean, contaminated and corrected signals.
- **PRV analysis:** compares pulse-to-pulse intervals and screened SDNN and RMSSD values.

## Current limitations

- No physical MAX86141 or BMI270 hardware has been tested.
- All current signals are generated in software.
- Simulated results cannot confirm real sensor performance on a wrist.
- Motion cancellation may behave differently with real movement and different users.
- PPG-derived PRV must not be presented as ECG-derived HRV.
- SpO2 accuracy has not been validated.
- No clinical validation has been performed.
- Battery life, BLE performance, enclosure, skin contact and PCB have not yet been validated.

## What interns should do

Before changing the code:

1. Read this README.
2. Set up the Python environment.
3. Run the existing simulation scripts.
4. Check the generated graphs and CSV files.
5. Understand what each metric means before changing thresholds or algorithms.
6. Keep a note of every change and why it was made.
7. Do not describe simulated results as real-world or clinical results.

When making changes, try to keep the existing scripts working. If a result changes, record the old value, the new value and what caused the difference.

## Project structure

```text
FitnessBand/
│
├── algorithms/       # Signal processing and algorithm code
├── data/
│   ├── raw/          # Input data
│   └── processed/    # Generated CSV results
├── docs/             # Project documentation
├── firmware/         # Future embedded firmware
├── models/           # Sensor and signal models
├── reports/          # Test reports and figures
├── simulations/      # Current simulation scripts
├── tests/            # Tests
├── README.md
└── check_setup.py
```

Some folders are prepared for future work and may currently be empty.

## Next work

The next phase will continue after the current PPG and movement tests are reviewed. Further work may include improving the simulation, testing more difficult movement conditions, and later connecting the software to real sensor hardware.

---

**Project note:** This is an early-stage virtual prototype. The goal right now is to learn, test the signal-processing pipeline and find problems before moving to physical hardware.
