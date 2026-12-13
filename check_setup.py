
import sys
import numpy as np
import scipy
import pandas as pd
import matplotlib
import plotly

print("FITNESS BAND DEVELOPMENT ENVIRONMENT")
print("-" * 45)

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Plotly:", plotly.__version__)

time = np.linspace(0, 10, 1000)
signal = np.sin(2 * np.pi * 1.2 * time)

print("\nSignal generation successful!")
print("Samples:", len(signal))
print("Sampling rate: 100 Hz")
print("Mean:", np.mean(signal))

print("\nALL CHECKS COMPLETED")
