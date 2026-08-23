import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import welch

# =========================
# Load data
# =========================
b = 95000
c = 120000
data = pd.read_csv("00000064.csv")

# =========================
# Remove trend / mean
# =========================
t = data["time_s"].values[b:c]
signal = data["P"].values[b:c] - np.mean(data["P"].values[b:c])

# =========================
# Noise level estimation
# =========================
noise_std = np.std(signal)
noise_rms = np.sqrt(np.mean(signal**2))

print(f"Noise STD : {noise_std:.6f}")
print(f"Noise RMS : {noise_rms:.6f}")

# =========================
# Gaussianity test
# =========================
k2, p = stats.normaltest(signal)

print(f"P-value for Gaussian test: {p:.6f}")

if p > 0.05:
    print("Likely Gaussian noise")
else:
    print("Not Gaussian noise")


#========================
# Signal
#========================
plt.plot(t,signal)
plt.xlabel("time")
plt.ylabel("Signal")
plt.show

# =========================
# Histogram
# =========================
plt.figure(figsize=(8,4))
plt.hist(signal, bins=50, density=True)
plt.title("Histogram of Signal")
plt.show()

# =========================
# Power Spectral Density
# =========================
f, Pxx = welch(signal, fs=10.0, nperseg=1024)

plt.figure(figsize=(8,4))
plt.semilogy(f, Pxx)
plt.title("Power Spectral Density")
plt.xlabel("Frequency")
plt.ylabel("PSD")
plt.show()


# =========================
# Noise type detection
# =========================
slope = np.polyfit(np.log(f[1:]), np.log(Pxx[1:]), 1)[0]

print(f"PSD slope = {slope:.2f}")

if abs(slope) < 0.2:
    print("Likely White Noise")
elif -1.3 < slope < -0.7:
    print("Likely Pink Noise")
elif -2.3 < slope < -1.7:
    print("Likely Brown Noise")
else:
    print("Other / mixed noise")

# =========================
# Autocorrelation
# =========================
autocorr = np.correlate(signal, signal, mode='full')
autocorr = autocorr[len(autocorr)//2:]

plt.figure(figsize=(8,4))
plt.plot(autocorr[:200])
plt.title("Autocorrelation")
plt.show()