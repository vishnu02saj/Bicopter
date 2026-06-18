import os
import numpy as np
import pandas as pd
import torch
import pybullet as p

from config.loader import load_structured_config
from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT
from aero.rotor_loads import RotorLoads


# =========================================================
# USER SETTINGS
# =========================================================
CONFIG_PATH = "config/quad_biplane.yaml"
OUTPUT_DIR = "bemt_predictions"

diff_rpm_values = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600]

cases = [
    {
        "name": "rotor_only_hover_mean4000_diffSweep.csv",
        "mean_rpm": 4000,
        "V_body": [0.0, 0.0, 0.0],
    },
    {
        "name": "rotor_only_axialClimb15_mean4500_diffSweep.csv",
        "mean_rpm": 4500,
        "V_body": [0.0, 0.0, 15.0],   # flip sign if your body-z convention needs it
    },
]

# No body rates for this sweep
PQR_BODY = [0.0, 0.0, 0.0]


# =========================================================
# HELPERS
# =========================================================
def rpm_to_omega(rpm):
    return rpm * 2.0 * np.pi / 60.0


def get_rotation_matrix(euler_deg, device):
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)


def build_rotor_manager(config_path):
    vehicle_cfg, flow, rotors_cfg, wings_cfg, fuselages, sim = load_structured_config(config_path)

    device = sim.device
    dtype = torch.float32
    cg = torch.tensor(vehicle_cfg.cg, device=device, dtype=dtype)
    IN_TO_M = 0.0254

    instantiated_rotors = []
    r_positions = []
    r_orientations = []
    r_rotations = []

    for r_cfg in rotors_cfg:
        geom = PropellerGeometry(f"aero/propeller/{r_cfg.geometry}", Nr=r_cfg.Nbet)
        af1 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_1}")
        af2 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_2}")

        solver = RotorBEMT(
            geom,
            af1,
            af2,
            r_cfg.r_cut * IN_TO_M,
            r_cfg.r_trans1 * IN_TO_M,
            r_cfg.r_trans2 * IN_TO_M,
            r_cfg.B,
            r_cfg.Npsi
        )

        instantiated_rotors.append(solver)

        pos = (torch.tensor(r_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M
        r_positions.append(pos)
        r_orientations.append(get_rotation_matrix(r_cfg.orientation, device=device))
        r_rotations.append(torch.tensor(r_cfg.rotation, device=device, dtype=dtype))

    rotor_manager = RotorLoads(
        rotors=instantiated_rotors,
        positions=r_positions,
        orientations=r_orientations,
        rotations=r_rotations,
        device=device
    )

    return rotor_manager, device


def get_case_row(rotor_manager, device, mean_rpm, diff_rpm, V_body, pqr_body):
    # Motor order: M1-M2-M3-M4
    # M1 and M3 are CCW
    # M2 and M4 are CW
    rpm_list = [
        mean_rpm + diff_rpm,  # M1
        mean_rpm - diff_rpm,  # M2
        mean_rpm - diff_rpm,  # M3
        mean_rpm + diff_rpm   # M4
    ]

    if min(rpm_list) < 0:
        raise ValueError(
            f"Negative RPM encountered for mean_rpm={mean_rpm}, diff_rpm={diff_rpm}: {rpm_list}"
        )

    Omega_list = [
        torch.tensor(rpm_to_omega(rpm), dtype=torch.float32, device=device)
        for rpm in rpm_list
    ]

    V_body_t = torch.tensor(V_body, dtype=torch.float32, device=device)
    pqr_body_t = torch.tensor(pqr_body, dtype=torch.float32, device=device)

    # Rotor-only loads
    total_F_rotors, total_M_rotors, v_inflow = rotor_manager.compute_rotor_loads(
        V_body_t, pqr_body_t, Omega_list
    )

    return {
        "mean_RPM": mean_rpm,
        "diff_RPM": diff_rpm,
        "motor1_RPM": rpm_list[0],
        "motor2_RPM": rpm_list[1],
        "motor3_RPM": rpm_list[2],
        "motor4_RPM": rpm_list[3],
        "Vx_mps": V_body[0],
        "Vy_mps": V_body[1],
        "Vz_mps": V_body[2],
        "p_radps": pqr_body[0],
        "q_radps": pqr_body[1],
        "r_radps": pqr_body[2],
        "Fx_N": total_F_rotors[0].item(),
        "Fy_N": total_F_rotors[1].item(),
        "Fz_N": total_F_rotors[2].item(),
        "Mx_Nm": total_M_rotors[0].item(),
        "My_Nm": total_M_rotors[1].item(),
        "Mz_Nm": total_M_rotors[2].item(),
    }


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    rotor_manager, device = build_rotor_manager(CONFIG_PATH)

    for case in cases:
        rows = []

        for diff_rpm in diff_rpm_values:
            rows.append(
                get_case_row(
                    rotor_manager=rotor_manager,
                    device=device,
                    mean_rpm=case["mean_rpm"],
                    diff_rpm=diff_rpm,
                    V_body=case["V_body"],
                    pqr_body=PQR_BODY
                )
            )

        df = pd.DataFrame(rows)
        output_path = os.path.join(OUTPUT_DIR, case["name"])
        df.to_csv(output_path, index=False)

        print(f"\nSaved: {output_path}")
        print(df)