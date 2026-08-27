# plot_trajectory.py
import pandas as pd
import matplotlib.pyplot as plt

def main():
    
    df = pd.read_csv('sim_trajectory.csv')

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle("Bicopter Simulation Trajectory", fontsize=16)

    # --- Position (world frame) ---
    ax = axes[0, 0]
    ax.plot(df["t"], df["x"], label="x")
    ax.plot(df["t"], df["y"], label="y")
    ax.plot(df["t"], df["z"], label="z")
    ax.set_title("Position (world frame)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position [m]")
    ax.legend()
    ax.grid(True)

    # --- Body-frame velocities ---
    ax = axes[0, 1]
    ax.plot(df["t"], df["u"], label="u")
    ax.plot(df["t"], df["v"], label="v")
    ax.plot(df["t"], df["w"], label="w")
    ax.set_title("Body-Frame Velocity")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Velocity [m/s]")
    ax.legend()
    ax.grid(True)

    # --- Body angular rates ---
    ax = axes[1, 0]
    ax.plot(df["t"], df["p"], label="p (roll rate)")
    ax.plot(df["t"], df["q"], label="q (pitch rate)")
    ax.plot(df["t"], df["r"], label="r (yaw rate)")
    ax.set_title("Body Angular Rates")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rate [rad/s]")
    ax.legend()
    ax.grid(True)

    # --- Forces (body frame) ---
    ax = axes[1, 1]
    ax.plot(df["t"], df["Fx"], label="Fx")
    ax.plot(df["t"], df["Fy"], label="Fy")
    ax.plot(df["t"], df["Fz"], label="Fz")
    ax.set_title("Aerodynamic Forces (body frame)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Force [N]")
    ax.legend()
    ax.grid(True)

    # --- Moments (body frame) ---
    ax = axes[2, 0]
    ax.plot(df["t"], df["Mx"], label="Mx")
    ax.plot(df["t"], df["My"], label="My")
    ax.plot(df["t"], df["Mz"], label="Mz")
    ax.set_title("Aerodynamic Moments (body frame)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Moment [N·m]")
    ax.legend()
    ax.grid(True)

    # --- Altitude vs. horizontal position (trajectory side view) ---
    ax = axes[2, 1]
    ax.plot(df["x"], df["z"], label="z vs x")
    ax.set_title("Altitude vs. X Position")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.legend()
    ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    plt.show()


if __name__ == "__main__":
    main()