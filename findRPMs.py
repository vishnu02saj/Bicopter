from all_rotor import *
import numpy as np
import pandas as pd

# ✅ BUILD the rotor system first
rotor_manager = build_rotor_manager()

# Initial guess
Omega_init = np.array([4000, 4000, 4000, 4000]) * 2*np.pi/60

yaw_target = np.linspace(0,1,11)
rows = []

for i in range(10):

    target_F = np.array([0.0, 0.0, 19.6])
    target_M = np.array([0.0, 0.0, yaw_target[i]])

    Omega_sol = converge_omega(
        rotor_manager, 
        target_F,
        target_M,
        Omega_init,
        lr_thrust=0.01,
        lr_yaw=1e-1,
        max_iter=150
    )

    F_net, M_net = compute_loads(rotor_manager, Omega_sol)

    rows.append({
        "Fz": F_net[2].item(),
        "Mz": M_net[2].item(),
        "Mz_tar": yaw_target[i],
        "Omega_diff": (Omega_sol[2] + Omega_sol[3] - Omega_sol[1] - Omega_sol[0]) / (2*np.pi/60)
    })

    print(Omega_sol / (2*np.pi/60))

# ✅ Correct DataFrame
df = pd.DataFrame(rows)

df.to_csv("Cant.csv", index=False)
print("Saved to Cant.csv")