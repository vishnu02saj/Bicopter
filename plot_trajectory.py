#!/usr/bin/env python3

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_column(df, candidates):
    """Utility to find the first matching column name from a list of possibilities."""
    for col in candidates:
        for c in df.columns:
            if c.strip().lower() == col.lower():
                return c
    return None


def plot_simulation_data(csv_path="sim_log.csv"):
    if not os.path.exists(csv_path):
        print(f"Error: File '{csv_path}' not found.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Detect Time Column
    time_col = find_column(df, ["time", "t", "timestamp", "time_now"])
    time = df[time_col] if time_col else np.arange(len(df))

    # Configure plot style
    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Bicopter Flight Simulation Telemetry", fontsize=16, fontweight="bold")

    # 1. 3D Trajectory
    ax_3d = fig.add_subplot(2, 3, 1, projection="3d")
    px = find_column(df, ["pos_x", "px", "x", "north"])
    py = find_column(df, ["pos_y", "py", "y", "east"])
    pz = find_column(df, ["pos_z", "pz", "z", "down", "alt", "altitude"])

    if px and py and pz:
        x_val, y_val = df[px], df[py]
        # Invert Z if NED 'down' frame is used
        z_val = -df[pz] if "down" in pz.lower() or "pos_z" in pz.lower() else df[pz]
        
        ax_3d.plot(x_val, y_val, z_val, label="Flight Path", color="tab:blue", lw=2)
        ax_3d.scatter(x_val.iloc[0], y_val.iloc[0], z_val.iloc[0], color="green", s=50, label="Start")
        ax_3d.scatter(x_val.iloc[-1], y_val.iloc[-1], z_val.iloc[-1], color="red", s=50, label="End")
        ax_3d.set_title("3D Position Trajectory")
        ax_3d.set_xlabel("North / X (m)")
        ax_3d.set_ylabel("East / Y (m)")
        ax_3d.set_zlabel("Altitude / Z (m)")
        ax_3d.legend(loc="upper right", fontsize="small")

    # 2. Position vs Time
    ax_pos = fig.add_subplot(2, 3, 2)
    if px: ax_pos.plot(time, df[px], label="X / North", color="tab:blue")
    if py: ax_pos.plot(time, df[py], label="Y / East", color="tab:orange")
    if pz: 
        z_label = "-Z (Altitude)" if "down" in pz.lower() or "pos_z" in pz.lower() else "Z"
        z_data = -df[pz] if "down" in pz.lower() or "pos_z" in pz.lower() else df[pz]
        ax_pos.plot(time, z_data, label=z_label, color="tab:green")
    ax_pos.set_title("Position vs Time")
    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("Position (m)")
    ax_pos.legend(loc="best")

    # 3. Attitude (Roll, Pitch, Yaw)
    ax_att = fig.add_subplot(2, 3, 3)
    r = find_column(df, ["roll", "phi", "att_r"])
    p_col = find_column(df, ["pitch", "theta", "att_p"])
    y = find_column(df, ["yaw", "psi", "att_y"])
    if r: ax_att.plot(time, df[r], label="Roll", color="tab:red")
    if p_col: ax_att.plot(time, df[p_col], label="Pitch", color="tab:green")
    if y: ax_att.plot(time, df[y], label="Yaw", color="tab:purple")
    ax_att.set_title("Attitude Angles")
    ax_att.set_xlabel("Time (s)")
    ax_att.set_ylabel("Angle (deg)")
    ax_att.legend(loc="best")

    # 4. Linear Velocities
    ax_vel = fig.add_subplot(2, 3, 4)
    vx = find_column(df, ["vel_x", "vx", "vn","u"])
    vy = find_column(df, ["vel_y", "vy", "ve","v"])
    vz = find_column(df, ["vel_z", "vz", "vd","w"])
    if vx: ax_vel.plot(time, df[vx], label="Vx / Vn", color="tab:blue")
    if vy: ax_vel.plot(time, df[vy], label="Vy / Ve", color="tab:orange")
    if vz: ax_vel.plot(time, df[vz], label="Vz / Vd", color="tab:green")
    ax_vel.set_title("Linear Velocity")
    ax_vel.set_xlabel("Time (s)")
    ax_vel.set_ylabel("Velocity (m/s)")
    ax_vel.legend(loc="best")

    # 5. Angular Velocities (Gyro)
    ax_gyro = fig.add_subplot(2, 3, 5)
    gx = find_column(df, ["gyro_x", "p", "wx", "omega_x"])
    gy = find_column(df, ["gyro_y", "q", "wy", "omega_y"])
    gz = find_column(df, ["gyro_z", "r", "wz", "omega_z"])
    if gx: ax_gyro.plot(time, df[gx], label="p (Roll rate)", color="tab:red")
    if gy: ax_gyro.plot(time, df[gy], label="q (Pitch rate)", color="tab:green")
    if gz: ax_gyro.plot(time, df[gz], label="r (Yaw rate)", color="tab:purple")
    ax_gyro.set_title("Body Angular Rates")
    ax_gyro.set_xlabel("Time (s)")
    ax_gyro.set_ylabel("Rate (rad/s or deg/s)")
    ax_gyro.legend(loc="best")

    # 6. Accelerations or Motor Controls
    ax_last = fig.add_subplot(2, 3, 6)
    o0 = find_column(df, ["omega_0", "rpm_0", "motor_0", "pwm_0", "m1"])
    o1 = find_column(df, ["omega_1", "rpm_1", "motor_1", "pwm_1", "m2"])
    
    if o0 or o1:
        if o0: ax_last.plot(time, df[o0], label="Motor 0 / Left", color="tab:cyan")
        if o1: ax_last.plot(time, df[o1], label="Motor 1 / Right", color="tab:magenta")
        ax_last.set_title("Motor Speeds / Controls")
        ax_last.set_ylabel("Command / Speed")
    else:
        # Fallback: Accelerations
        ax = find_column(df, ["accel_x", "ax"])
        ay = find_column(df, ["accel_y", "ay"])
        az = find_column(df, ["accel_z", "az"])
        if ax: ax_last.plot(time, df[ax], label="Ax", color="tab:blue")
        if ay: ax_last.plot(time, df[ay], label="Ay", color="tab:orange")
        if az: ax_last.plot(time, df[az], label="Az", color="tab:green")
        ax_last.set_title("Specific Accelerations")
        ax_last.set_ylabel("Accel ($m/s^2$)")

    ax_last.set_xlabel("Time (s)")
    ax_last.legend(loc="best")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_filename = "simulation_plots.png"
    plt.savefig(output_filename, dpi=300)
    print(f"Plot dashboard saved successfully as '{output_filename}'.")
    plt.show()


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "sim_log.csv"
    plot_simulation_data(csv_file)
