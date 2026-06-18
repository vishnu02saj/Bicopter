import os
import math
import pandas as pd
import torch
import numpy as np

from aero.read_airfoil import AirfoilData
from aero.LLT import WingLLT


def evaluate_case(wing, alpha_deg, velocity, rho, delta_left_deg, delta_right_deg):
    alpha_rad = math.radians(alpha_deg)

    # Match the convention used in WingLLT:
    # alpha_geo = atan2(-V_z, V_x)
    V_wing = torch.tensor(
        [velocity * math.cos(alpha_rad), 0.0, -velocity * math.sin(alpha_rad)],
        dtype=torch.float32
    )

    # Static aerodynamic evaluation
    v_left = torch.zeros(3, dtype=torch.float32)
    v_right = torch.zeros(3, dtype=torch.float32)
    omega = torch.zeros(3, dtype=torch.float32)

    # No prop inflow for this standalone wing sweep
    prop_y = 0.0
    prop_diameter = 0.0

    Gamma, cl_dist, cd_dist, cm_dist, w_ind = wing.solve(
        V_wing=V_wing,
        v_left=v_left,
        v_right=v_right,
        prop_y=prop_y,
        prop_diameter=prop_diameter,
        omega=omega,
        delta=[delta_left_deg, delta_right_deg]
    )

    res = wing.compute_forces_and_moments(
        V_wing=V_wing,
        v_left=v_left,
        v_right=v_right,
        prop_y=prop_y,
        prop_diameter=prop_diameter,
        omega=omega,
        Gamma=Gamma,
        cl=cl_dist,
        cd=cd_dist,
        cm=cm_dist,
        w=w_ind
    )

    Fx = float(res["Fx"].item())
    Fy = float(res["Fy"].item())
    Fz = float(res["Fz"].item())
    Mx = float(res["Mx"].item())
    My = float(res["My"].item())
    Mz = float(res["Mz"].item())

    qinf = 0.5 * rho * velocity**2
    S = wing.S
    b = wing.b
    c_ref = S / b

    # Convert body-axis forces to Lift/Drag
    Lift = Fx * math.sin(alpha_rad) + Fz * math.cos(alpha_rad)
    Drag = -Fx * math.cos(alpha_rad) + Fz * math.sin(alpha_rad)
    SideForce = Fy

    CL = Lift / (qinf * S)
    CD = Drag / (qinf * S)
    CS = SideForce / (qinf * S)

    Cl = Mx / (qinf * S * (b/2))
    Cm = -My / (qinf * S * c_ref)
    Cn = -Mz / (qinf * S * (b/2))

    return {
        "alpha_deg": alpha_deg,
        "delta_left_deg": delta_left_deg,
        "delta_right_deg": delta_right_deg,
        "V_mps": velocity,
        "qinf_Pa": qinf,
        "Fx_N": Fx,
        "Fy_N": Fy,
        "Fz_N": Fz,
        "Mx_Nm": Mx,
        "My_Nm": My,
        "Mz_Nm": Mz,
        "Lift_N": Lift,
        "Drag_N": Drag,
        "SideForce_N": SideForce,
        "CL": CL,
        "CD": CD,
        "CS": CS,
        "Cl": Cl,
        "Cm": Cm,
        "Cn": Cn,
    }


def main():
    # ------------------------------------------------------------
    # USER INPUTS
    # ------------------------------------------------------------
    device = "cpu"
    rho = 1.225
    velocity = -14.6
    aoa_list = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16]#np.linspace(-180,180,180).tolist()
    deflection_list = [0, 5, 10, 15, 20]

    # Geometry
    IN_TO_M = 0.0254
    span_in = 25#22.0
    chord_in = 4.2#7.33

    # IMPORTANT:
    # replace this with your actual outboard flap/aileron span in inches
    aileron_span_in = 5.4

    N = 40

    # Replace with your actual airfoil file name from aero/airfoils/
    airfoil_file = 'rc4(10)_100k.dat'#"naca2414_100k.dat"

    # Output folder
    output_dir = "llt_predictions"
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------
    # BUILD OBJECTS
    # ------------------------------------------------------------
    airfoil = AirfoilData(f"aero/airfoils/{airfoil_file}")

    wing = WingLLT(
        span=span_in * IN_TO_M,
        chord=chord_in * IN_TO_M,
        N=N,
        aileron_span=aileron_span_in * IN_TO_M,
        rho=rho,
        airfoil=airfoil,
        device=device
    )

    # ------------------------------------------------------------
    # DEFLECTION SWEEP
    # ------------------------------------------------------------
    for delta_deg in deflection_list:
        rows = []

        for alpha_deg in aoa_list:
            # Symmetric flap deflection on both sides
            row = evaluate_case(
                wing=wing,
                alpha_deg=alpha_deg,
                velocity=velocity,
                rho=rho,
                delta_left_deg=-delta_deg,
                delta_right_deg=delta_deg
            )
            rows.append(row)

        df = pd.DataFrame(rows)
        out_csv = os.path.join(output_dir, f"{delta_deg}deg_deflection.csv")
        df.to_csv(out_csv, index=False)
        print(f"Saved {out_csv}")

    print("Done.")


if __name__ == "__main__":
    main()