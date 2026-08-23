#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks, butter, filtfilt


# ==========================
# USER CONFIG
# ==========================

CSV_FILE = "00000067.csv"

TIME_COLUMN = "time"


# Plot/analysis time window
T_START =  230       # seconds   #640, 220, 230 , 260
T_END =    270       # seconds    #700, 260, 270, 300


# Low pass filter
CUTOFF_FREQ = 5.0   # Hz
FILTER_ORDER = 4


# Signals to analyze
SIGNALS = [
    "PE",
    "VE",
    "Roll",
    "P",
    "rpm1",
    "rpm2",
    "AccY",
    "AccZ",
    "GyrX"
]


# Sampling frequency if time column is missing
DEFAULT_FS = 300.0   # Hz



# ==========================
# FILTER FUNCTIONS
# ==========================

def lowpass_filter(data, cutoff, fs, order=4):
    """
    Zero phase low pass Butterworth filter
    """

    nyquist = 0.5 * fs

    normal_cutoff = cutoff / nyquist

    b, a = butter(
        order,
        normal_cutoff,
        btype="low",
        analog=False
    )

    filtered = filtfilt(
        b,
        a,
        data
    )

    return filtered



# ==========================
# FFT FUNCTIONS
# ==========================

def compute_fft(data, fs):
    """
    Compute single-sided FFT
    """

    N = len(data)

    # remove DC component
    data = data - np.mean(data)

    fft = np.fft.fft(data)

    freq = np.fft.fftfreq(
        N,
        1/fs
    )

    magnitude = np.abs(fft) / N


    # positive frequencies only
    idx = freq >= 0

    freq = freq[idx]
    magnitude = magnitude[idx]


    # single-sided compensation
    magnitude[1:] *= 2


    return freq, magnitude



def dominant_frequency(freq, magnitude, min_freq=0.5):

    mask = freq > min_freq

    peaks, _ = find_peaks(
        magnitude[mask]
    )


    if len(peaks) == 0:
        return None


    peak_mag = magnitude[mask][peaks]
    peak_freq = freq[mask][peaks]


    idx = np.argmax(
        peak_mag
    )


    return (
        peak_freq[idx],
        peak_mag[idx]
    )

# ==========================
# MAIN
# ==========================

df = pd.read_csv(CSV_FILE)

# determine sampling rate from full log
if TIME_COLUMN in df.columns:

    t_full = df[TIME_COLUMN].values

    dt = np.mean(np.diff(t_full))
    fs = 1.0 / dt

else:

    fs = DEFAULT_FS
    t_full = np.arange(len(df)) / fs



print("--------------------------------")
print(f"Full samples : {len(df)}")
print(f"Fs           : {fs:.2f} Hz")
print("--------------------------------")



# ==========================
# SELECT ONLY USER WINDOW
# ==========================

window = (
    (t_full >= T_START)
    &
    (t_full <= T_END)
)


# This is the ONLY data used afterwards
t = t_full[window]


print("--------------------------------")
print(f"Analysis window:")
print(f"Start : {t[0]:.3f} s")
print(f"End   : {t[-1]:.3f} s")
print(f"Samples used : {len(t)}")
print("--------------------------------")



# ==========================
# ANALYSIS LOOP
# ==========================

for signal in SIGNALS:


    if signal not in df.columns:
        print(f"Skipping {signal}: not found")
        continue



    # ONLY selected window
    raw = df[signal].values[window]



    # Filter ONLY selected window
    filtered = lowpass_filter(
        raw,
        CUTOFF_FREQ,
        fs,
        FILTER_ORDER
    )


    # FFT ONLY selected window
    freq, mag = compute_fft(
        filtered,
        fs
    )


    peak = dominant_frequency(
        freq,
        mag
    )


    if peak:

        print(
            f"{signal:10s} "
            f"Dominant frequency: "
            f"{peak[0]:8.3f} Hz "
            f"Amplitude: {peak[1]:.4f}"
        )



    # ----------------------
    # Time plot
    # ----------------------

    plt.figure(figsize=(10,4))

    plt.plot(
        t,
        raw,
        label="Raw"
    )

    plt.plot(
        t,
        filtered,
        label=f"LPF {CUTOFF_FREQ} Hz"
    )


    plt.xlabel("Time (s)")
    plt.ylabel(signal)

    plt.title(
        f"{signal} "
        f"({T_START}-{T_END}s)"
    )

    plt.grid()
    plt.legend()

    plt.tight_layout()



    # ----------------------
    # FFT plot
    # ----------------------

    plt.figure(figsize=(10,4))


    plt.plot(
        freq,
        mag
    )


    plt.xlabel(
        "Frequency (Hz)"
    )

    plt.ylabel(
        "Magnitude"
    )

    plt.title(
        f"{signal} FFT "
        f"({T_START}-{T_END}s)"
    )


    plt.xlim(
        0,
        5
    )


    plt.grid()

    plt.tight_layout()



plt.show()