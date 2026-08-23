#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------
# Load CSV
# ------------------------------------
csv_file = "velocity_test_log.csv"
df = pd.read_csv(csv_file)

# ------------------------------------
# Normalize time
# ------------------------------------
t = df["time"] - df["time"].iloc[0]

# ------------------------------------
# Plot VX
# ------------------------------------
plt.figure(figsize=(10,4))

plt.plot(t, df["vx_des"], label="Desired", linewidth=2)
plt.plot(t, df["vx"], label="Actual", linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Velocity (m/s)")
plt.title("Forward Velocity")
plt.grid(True)
plt.legend()

# ------------------------------------
# XY Trajectory
# ------------------------------------
plt.figure(figsize=(6,6))

plt.plot(df["x"], df["y"], linewidth=2)
plt.scatter(df["x"].iloc[0], df["y"].iloc[0], c="green", label="Start")
plt.scatter(df["x"].iloc[-1], df["y"].iloc[-1], c="red", label="End")

plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("XY Trajectory")
plt.axis("equal")
plt.grid(True)
plt.legend()

# ------------------------------------
# XZ Trajectory
# ------------------------------------
plt.figure(figsize=(8,5))

plt.plot(df["x"], -df["z"], linewidth=2)
plt.scatter(df["x"].iloc[0], -df["z"].iloc[0], c="green", label="Start")
plt.scatter(df["x"].iloc[-1], -df["z"].iloc[-1], c="red", label="End")

plt.xlabel("X (m)")
plt.ylabel("Altitude (m)")
plt.title("XZ Trajectory")
plt.grid(True)
plt.legend()

plt.show()