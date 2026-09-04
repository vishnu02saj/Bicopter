#!/usr/bin/env python3

import os
# Force OpenGL 3.3 and GLSL 1.50 override BEFORE importing pybullet
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["MESA_GLSL_VERSION_OVERRIDE"] = "150"


import argparse
import numpy as np
import torch
import pybullet as p
import pybullet_data
import time

# Custom Aero Imports
from config.loader import load_structured_config
from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT
from aero.simple_rotor import SimpleRotor
from aero.LLT import WingLLT
from aero.rotor_loads import RotorLoads
from aero.wing_loads import WingLoads
from aero.fuselage_loads import FlatPlateFuselage, FuselageLoads
from vehicle_load import VehicleDynamics


def parse_args():
    parser = argparse.ArgumentParser(description="Bicopter PyBullet Simulator")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
    parser.add_argument("--output", type=str, default="sim_trajectory.csv", help="Output filename")
    parser.add_argument("--rpm", type=float, default=None,
                        help="Constant RPM applied to both rotors (open-loop demo)")
    return parser.parse_args()


def get_rotation_matrix(euler_deg, device):
    """Converts Euler angles (deg) to a 3x3 rotation matrix tensor."""
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)


def build_managers(rotors_cfg, wings_cfg, fuselages, flow, cg, device, dtype):
    IN_TO_M = 0.0254

    # ---------------- Rotors ----------------
    instantiated_rotors, r_positions, r_orientations, r_rotations = [], [], [], []
    for r_cfg in rotors_cfg:
        geom = PropellerGeometry(f"aero/propeller/{r_cfg.geometry}", Nr=r_cfg.Nbet, device=device)
        af1 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_1}", device=device)
        af2 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_2}", device=device)

        # solver = RotorBEMT(
        #     geom, af1, af2,
        #     r_cfg.r_cut * IN_TO_M,
        #     r_cfg.r_trans1 * IN_TO_M,
        #     r_cfg.r_trans2 * IN_TO_M,
        #     r_cfg.B,
        #     r_cfg.Npsi,
        #     rho=flow.density,
        #     device=device,
        # )
        solver = SimpleRotor(Kt=0.00002624594, Kq=0.0,
                                              device=device)  # Use SimpleRotor for testing      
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
        device=device,
    )

    # ---------------- Wings ----------------
    instantiated_wings, w_positions, w_orientations, w_params = [], [], [], []
    for w_cfg in wings_cfg:
        af = AirfoilData(f"aero/airfoils/{w_cfg.airfoil}", device=device)
        solver = WingLLT(
            span=w_cfg.span * IN_TO_M,
            chord=w_cfg.chord * IN_TO_M,
            N=w_cfg.N,
            aileron_span=w_cfg.aileron_span * IN_TO_M,
            rho=flow.density,
            airfoil=af,
            device=device,
        )
        instantiated_wings.append(solver)
        w_positions.append((torch.tensor(w_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M)
        w_orientations.append(get_rotation_matrix(w_cfg.orientation, device=device))
        w_params.append({
            'prop_y': abs(rotors_cfg[0].position[1]) * IN_TO_M,
            'prop_dia': rotors_cfg[0].diameter * IN_TO_M,
        })

    wing_manager = WingLoads(
        instantiated_wings, w_positions, w_orientations, w_params, device=device
    )

    # ---------------- Fuselages ----------------
    instantiated_fuselages, f_positions, f_orientations = [], [], []
    for f_cfg in fuselages:
        fuse_model = FlatPlateFuselage(
            area=f_cfg.area * (IN_TO_M ** 2),   # in^2 -> m^2
            length=f_cfg.length * IN_TO_M,
            rho=flow.density,
            device=device,
        )
        instantiated_fuselages.append(fuse_model)
        pos = (torch.tensor(f_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M
        f_positions.append(pos)
        f_orientations.append(get_rotation_matrix(f_cfg.orientation, device=device))

    fuse_manager = FuselageLoads(
        instantiated_fuselages, f_positions, f_orientations, device=device
    )

    return rotor_manager, wing_manager, fuse_manager


def main():
    args = parse_args()
    vehicle_cfg, flow, rotors_cfg, wings_cfg, fuselages, sim = load_structured_config(args.config)

    device = sim.device
    dtype = torch.float32
    cg = torch.tensor(vehicle_cfg.cg, device=device, dtype=dtype)

    rotor_manager, wing_manager, fuse_manager = build_managers(
        rotors_cfg, wings_cfg, fuselages, flow, cg, device, dtype
    )

    vehicle = VehicleDynamics(
        vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=device
    )

    # ---------------- PyBullet setup ----------------
    if sim.gui:
        cid = p.connect(p.GUI)
        if cid < 0:
            print("GUI connect failed, falling back to DIRECT")
            cid = p.connect(p.DIRECT)
    else:
        cid = p.connect(p.DIRECT)

    if cid < 0:
        raise RuntimeError("PyBullet connection failed (both GUI and DIRECT).")

    print(f"PyBullet connected with id={cid}")
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -sim.gravity)
    p.setTimeStep(sim.dt)

    try:
        p.loadURDF("plane.urdf")
    except Exception as e:
        print("Error loading plane.urdf:", e)
        # Not fatal – you can comment this out entirely if needed.

    # Inertia diagonal from YAML: [Ixx, ., Iyy, ., ., ., ., ., Izz]
    I = vehicle_cfg.inertia
    Ixx, Iyy, Izz = I[0], I[4], I[8]

    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.05])
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.05],
                              rgbaColor=[0.2, 0.4, 0.9, 1])
    start_pos = [0, 0, 0]
    start_orn = [0, 0, 0, 1]  # identity quaternion: roll=pitch=yaw=0
    body = p.createMultiBody(
        baseMass=vehicle_cfg.mass,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=start_pos,
        baseOrientation=start_orn,
    )
    p.changeDynamics(body, -1, localInertiaDiagonal=[Ixx, Iyy, Izz])

    # ---------------- Control inputs (open-loop demo) ----------------
    rpm = args.rpm if args.rpm is not None else 6000.0
    omega = rpm * 2.0 * np.pi / 60.0
    Omega_list = np.array([omega, omega])          # [rotor0, rotor1]
    deltas = torch.tensor([0, 0, 0, 0], device=device, dtype=dtype)
    V_wind_body = torch.zeros(3, device=device, dtype=dtype)

    n_steps = int(sim.duration / sim.dt)
    results = []

    
    for step in range(n_steps):
        t = step * sim.dt

        # --- Read state from PyBullet ---
        pos, orn = p.getBasePositionAndOrientation(body)
        lin_vel_w, ang_vel_w = p.getBaseVelocity(body)

        mat = p.getMatrixFromQuaternion(orn)
        R_b2w = torch.tensor(mat, device=device, dtype=dtype).view(3, 3)
        R_w2b = R_b2w.t()

        V_body = R_w2b @ torch.tensor(lin_vel_w, device=device, dtype=dtype)
        pqr_body = R_w2b @ torch.tensor(ang_vel_w, device=device, dtype=dtype)

        # --- Query the aero model (body frame forces/moments) ---
        F_aero, M_aero = vehicle.compute_aero_loads(
            V_body, pqr_body, Omega_list, deltas, V_wind_body
        )

        F = F_aero.detach().cpu().numpy().tolist()
        M = M_aero.detach().cpu().numpy().tolist()

        # Apply in body frame; PyBullet adds gravity automatically.
        p.applyExternalForce(body, -1, forceObj=F, posObj=[0, 0, 0], flags=p.LINK_FRAME)
        p.applyExternalTorque(body, -1, torqueObj=M, flags=p.LINK_FRAME)

        p.stepSimulation()

        results.append({
            't': t,
            'x': pos[0], 'y': pos[1], 'z': pos[2],
            'u': V_body[0].item(), 'v': V_body[1].item(), 'w': V_body[2].item(),
            'p': pqr_body[0].item(), 'q': pqr_body[1].item(), 'r': pqr_body[2].item(),
            'Fx': F[0], 'Fy': F[1], 'Fz': F[2],
            'Mx': M[0], 'My': M[1], 'Mz': M[2],
        })

        if sim.gui:
            time.sleep(sim.dt)

    p.disconnect()

    import pandas as pd
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Simulation results saved to {args.output}")


if __name__ == "__main__":
    main()