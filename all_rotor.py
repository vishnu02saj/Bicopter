import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import pybullet as p

from pathlib import Path
from config.loader import load_structured_config

from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT
from aero.rotor_loads import RotorLoads

def parse_args():
    parser = argparse.ArgumentParser(
        description="Quadrotor Biplane Simulator"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to aircraft YAML (e.g. config/quad_biplane.yaml)"
    )

    return parser.parse_args()

def get_rotation_matrix(euler_deg, device):
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device).view(3, 3)

def build_rotor_manager(config_path="config/quad_biplane.yaml"):
    vehicle, flow, rotors_cfg, _, _, sim = load_structured_config(config_path)
    device = sim.device
    cg = vehicle.cg

    instantiated_solvers = []
    positions = []
    orientations = []
    rotations = []

    for r_cfg in rotors_cfg:
        geom_path = "aero/propeller/" + r_cfg.geometry
        af1_path = "aero/airfoils/" + r_cfg.airfoil_1
        af2_path = "aero/airfoils/" + r_cfg.airfoil_2
        
        geom = PropellerGeometry(geom_path, Nr=r_cfg.Nbet)
        airfoil_1 = AirfoilData(af1_path)
        airfoil_2 = AirfoilData(af2_path)
        
        solver = RotorBEMT(
            geom, airfoil_1, airfoil_2, 
            r_cfg.r_cut * 0.0254, 
            r_cfg.r_trans1 * 0.0254, 
            r_cfg.r_trans2 * 0.0254,
            r_cfg.B,
            r_cfg.Npsi
        )
        
        instantiated_solvers.append(solver)
        positions.append((torch.tensor(r_cfg.position, device=device) 
                         - torch.tensor(cg, device=device)) * 0.0254)
        orientations.append(get_rotation_matrix(r_cfg.orientation, device=device))
        rotations.append(torch.tensor(r_cfg.rotation, device=device))

    rotor_manager = RotorLoads(
        rotors=instantiated_solvers,
        positions=positions,
        orientations=orientations,
        rotations=rotations,
        device=device
    )

    return rotor_manager


def compute_loads(rotor_manager, Omega_list, V_body=None):
    if V_body is None:
        V_body = torch.tensor([0.0, 0.0, 0.0])

    F_net, M_net = rotor_manager.compute_rotor_loads(V_body, Omega_list)
    return F_net, M_net

from scipy.optimize import root

def converge_omega(rotor_manager, target_F, target_M, 
                        Omega_init, lr_thrust=1e-3, lr_yaw=1e-3, max_iter=200):

    Omega = Omega_init.copy()

    for i in range(max_iter):
        F_net, M_net = compute_loads(rotor_manager, Omega)

        Fz = F_net[2].item()
        Mz = M_net[2].item()

        err_Fz = Fz - target_F[2]
        err_Mz = Mz - target_M[2]

        print(f"Iter {i}, Fz: {Fz:.4f}, Mz: {Mz:.4f}, err_Fz: {err_Fz:.4f}, err_Mz: {err_Mz:.4f}")

        if abs(err_Fz) < 1e-3 and abs(err_Mz) < 1e-3:
            break

        # --- thrust update (all rotors equally) ---
        Omega -= lr_thrust * err_Fz * Omega

        # --- roll update (differential) ---
        # ASSUMPTION: rotors [0,3] on one side, [1,2] on the other
        yaw_update = lr_yaw * err_Mz * Omega

        Omega[0] += yaw_update[0]
        Omega[3] -= yaw_update[3]
        Omega[1] += yaw_update[1]
        Omega[2] -= yaw_update[2]

    return Omega