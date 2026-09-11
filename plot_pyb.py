#!/usr/bin/env python3
import argparse
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def plot_simulation_log(csv_path):
    if not os.path.exists(csv_path):
        print(f"Error: Log file '{csv_path}' not found.")
        sys.exit(1)

    print(f"Loading log data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Convert Quaternions [x, y, z, w] to Euler Angles [Roll, Pitch, Yaw] in degrees
    quats = df[["orn_x", "orn_y", "orn_z", "orn_w"]].to_numpy()
    rotations = R.from_quat(quats)
    eulers_deg = rotations.as_euler("xyz", degrees=True)

    df["roll_deg"] = eulers_deg[:, 0]
    df["pitch_deg"] = eulers_deg[:, 1]
    df["yaw_deg"] = eulers_deg[:, 2]

    time = df["time"]

    # Create Dashboard Figure
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f"PyBullet Simulation Analysis — {os.path.basename(csv_path)}", fontsize=16, fontweight="bold")

    # 1. Position
    ax1 = fig.add_subplot(4, 2, 1)
    ax1.plot(time, df["pos_x"], label="X (Forward)", color="r")
    ax1.plot(time, df["pos_y"], label="Y (Left)", color="g")
    ax1.plot(time, df["pos_z"], label="Z (Up)", color="b")
    ax1.set_title("Position [m]")
    ax1.set_ylabel("Position (m)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right")

    # 2. Attitude (Euler Angles)
    ax2 = fig.add_subplot(4, 2, 2)
    ax2.plot(time, df["roll_deg"], label="Roll (ϕ)", color="r")
    ax2.plot(time, df["pitch_deg"], label="Pitch (θ)", color="g")
    ax2.plot(time, df["yaw_deg"], label="Yaw (ψ)", color="b")
    ax2.set_title("Attitude [deg]")
    ax2.set_ylabel("Angle (deg)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right")

    # 3. Linear Velocities
    ax3 = fig.add_subplot(4, 2, 3)
    ax3.plot(time, df["lin_vel_x"], label="Vx", color="r")
    ax3.plot(time, df["lin_vel_y"], label="Vy", color="g")
    ax3.plot(time, df["lin_vel_z"], label="Vz", color="b")
    ax3.set_title("Linear Velocity [m/s]")
    ax3.set_ylabel("Velocity (m/s)")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="upper right")

    # 4. Angular Velocities
    ax4 = fig.add_subplot(4, 2, 4)
    ax4.plot(time, np.degrees(df["ang_vel_x"]), label="P (Roll rate)", color="r")
    ax4.plot(time, np.degrees(df["ang_vel_y"]), label="Q (Pitch rate)", color="g")
    ax4.plot(time, np.degrees(df["ang_vel_z"]), label="R (Yaw rate)", color="b")
    ax4.set_title("Angular Rates [deg/s]")
    ax4.set_ylabel("Rate (deg/s)")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="upper right")

    # 5. Aerodynamic Forces
    ax5 = fig.add_subplot(4, 2, 5)
    ax5.plot(time, df["F_aero_x"], label="Fx", color="tab:orange")
    ax5.plot(time, df["F_aero_y"], label="Fy", color="tab:green")
    ax5.plot(time, df["F_aero_z"], label="Fz", color="tab:purple")
    ax5.set_title("Aerodynamic Forces [N]")
    ax5.set_ylabel("Force (N)")
    ax5.grid(True, linestyle="--", alpha=0.6)
    ax5.legend(loc="upper right")

    # 6. Aerodynamic Moments
    ax6 = fig.add_subplot(4, 2, 6)
    ax6.plot(time, df["M_aero_x"], label="Mx (Roll)", color="tab:orange")
    ax6.plot(time, df["M_aero_y"], label="My (Pitch)", color="tab:green")
    ax6.plot(time, df["M_aero_z"], label="Mz (Yaw)", color="tab:purple")
    ax6.set_title("Aerodynamic Moments [N·m]")
    ax6.set_ylabel("Torque (N·m)")
    ax6.grid(True, linestyle="--", alpha=0.6)
    ax6.legend(loc="upper right")

    # 7. Rotor Speeds
    ax7 = fig.add_subplot(4, 2, 7)
    ax7.plot(time, df["omega_0"], label="Rotor 0", color="c")
    ax7.plot(time, df["omega_1"], label="Rotor 1", color="m")
    ax7.set_title("Rotor Speeds [rad/s]")
    ax7.set_xlabel("Time (s)")
    ax7.set_ylabel("Speed (rad/s)")
    ax7.grid(True, linestyle="--", alpha=0.6)
    ax7.legend(loc="upper right")

    # 8. 3D Flight Path
    ax8 = fig.add_subplot(4, 2, 8, projection="3d")
    ax8.plot(df["pos_x"], df["pos_y"], df["pos_z"], color="blue", linewidth=1.5)
    ax8.scatter(df["pos_x"].iloc[0], df["pos_y"].iloc[0], df["pos_z"].iloc[0], color="green", label="Start")
    ax8.scatter(df["pos_x"].iloc[-1], df["pos_y"].iloc[-1], df["pos_z"].iloc[-1], color="red", label="End")
    ax8.set_title("3D Position Trajectory")
    ax8.set_xlabel("X (m)")
    ax8.set_ylabel("Y (m)")
    ax8.set_zlabel("Z (m)")
    ax8.legend(loc="upper right")

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot PyBullet telemetry log CSV")
    parser.add_argument(
        "--file",
        type=str,
        default="pybullet_sim_log.csv",
        help="Path to CSV log file (default: pybullet_sim_log.csv)"
    )
    args = parser.parse_args()
    plot_simulation_log(args.file)