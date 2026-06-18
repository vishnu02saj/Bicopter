import os
import math
import pandas as pd
import torch
import numpy as np

from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT


def evaluate_rotor_case(solver, rpm, vc_mps, rotation):
    """
    Evaluates the rotor state for a given RPM and climb velocity
    using the provided RotorBEMT instance.
    """
    # Convert RPM to Omega (rad/s)
    omega_rads = rpm * (math.pi / 30.0)
    
    # ------------------------------------------------------------
    # SOLVER EVALUATION
    # ------------------------------------------------------------
    # Vinf is 0.0 for standard axial climb sweeps
    res = solver.solve(
        Omega=omega_rads, 
        rotation=rotation, 
        Vinf=0.0, 
        Vc=vc_mps
    )

    # Extract forces and inflow, ensuring they are Python floats
    def get_float(val):
        return float(val.item()) if isinstance(val, torch.Tensor) else float(val)

    vi = get_float(res["vi"])
    T = get_float(res["Fz"])   # Fz represents Thrust
    Q = get_float(res["Mz"])   # Mz represents Torque
    
    # Mechanical Power
    P = Q * omega_rads

    # ------------------------------------------------------------
    # NON-DIMENSIONAL COEFFICIENTS
    # ------------------------------------------------------------
    n = rpm / 60.0
    
    # Extract radius from the solver to compute Diameter
    R_val = get_float(solver.R)
    D = R_val * 2.0
    rho = solver.rho

    if n > 0 and rho > 0:
        CT = T / (rho * n**2 * D**4)
        CQ = Q / (rho * n**2 * D**5)
        CP = P / (rho * n**3 * D**5)
        Advance_Ratio_J = vc_mps / (n * D)
    else:
        CT, CQ, CP, Advance_Ratio_J = 0.0, 0.0, 0.0, 0.0

    # Propulsive efficiency (relevant when Vc > 0)
    if CP != 0 and Advance_Ratio_J > 0:
        efficiency = (Advance_Ratio_J * CT) / CP
    else:
        efficiency = 0.0

    return {
        "V_c_mps": vc_mps,
        "RPM": rpm,
        "Advance_Ratio_J": Advance_Ratio_J,
        "Inflow_vi_mps": vi,
        "Thrust_N": T,
        "Torque_Nm": Q,
        "Power_W": P,
        "CT": CT,
        "CQ": CQ,
        "CP": CP,
        "Efficiency": efficiency,
        "Fx_N": get_float(res["Fx"]),
        "Fy_N": get_float(res["Fy"]),
        "Mx_Nm": get_float(res["Mx"]),
        "My_Nm": get_float(res["My"])
    }


def main():
    
    device = "cpu"
    rho = 1.225
    
    # Sweep lists
    vc_list = np.linspace(0,20,20).tolist()  # Climb velocities (Vc) in m/s
    rpm_list = [2000, 3000]
    
    # Output folder
    output_dir = "bemt_predictions"
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------
    # ROTOR CONFIGURATION
    # ------------------------------------------------------------
    geometry_file = "18x10E_goem.dat" #"12x8E_goem.dat"
    airfoil_1_file = "E63_500k.dat"
    airfoil_2_file = "naca4412_500k.dat"
    
    r_cut_in = 0.62#0.4
    r_trans1_in = 2.00#1.10
    r_trans2_in = 5.76#4.39
    
    Nbet = 40  # Number of radial elements
    Npsi = 36  # Azimuthal resolution
    B = 2      # Number of blades
    rotation = 1  # 1 for CW, -1 for CCW

    # Conversions
    IN_TO_M = 0.0254
    r_cut = r_cut_in * IN_TO_M
    r_trans1 = r_trans1_in * IN_TO_M
    r_trans2 = r_trans2_in * IN_TO_M

    # ------------------------------------------------------------
    # BUILD OBJECTS
    # ------------------------------------------------------------
    geom = PropellerGeometry(f"aero/propeller/{geometry_file}", Nr=Nbet)
    airfoil_1 = AirfoilData(f"aero/airfoils/{airfoil_1_file}")
    airfoil_2 = AirfoilData(f"aero/airfoils/{airfoil_2_file}")

    # Initialize the specific RotorBEMT class you provided
    solver = RotorBEMT(
        rotor_geom=geom, 
        airfoil_1=airfoil_1, 
        airfoil_2=airfoil_2, 
        r_cut=r_cut, 
        r_trans1=r_trans1, 
        r_trans2=r_trans2, 
        B=B, 
        Npsi=Npsi,
        rho=rho,
        device=device
    )

    # ------------------------------------------------------------
    # SWEEP EXECUTION
    # ------------------------------------------------------------
    for rpm in rpm_list:
        rows = []

        for vc in vc_list:
            row = evaluate_rotor_case(
                solver=solver,
                rpm=rpm,
                vc_mps=vc,
                rotation=rotation
            )
            rows.append(row)

        # Export to CSV
        df = pd.DataFrame(rows)
        out_csv = os.path.join(output_dir, f"Vc_{rpm}_vc_sweep.csv")
        df.to_csv(out_csv, index=False)
        print(f"Saved {out_csv}")

    print("Sweep Complete.")


if __name__ == "__main__":
    main()