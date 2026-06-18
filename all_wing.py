from aero.read_airfoil import AirfoilData
from aero.LLT import WingLLT

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import pybullet as p

from pathlib import Path
from config.loader import load_structured_config

from aero.wing_loads import WingLoads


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


device = "cpu"

_, flow, _, wings_cfg, _ = load_structured_config("config/quad_biplane.yaml")

instantiated_wings = []
w_positions = []
w_orientations = []

for w_cfg in wings_cfg:
  
    af_path = "aero/airfoils/" + w_cfg.airfoil
    airfoil = AirfoilData(af_path)
    
    solver = WingLLT(
        span=w_cfg.span * 0.0254,
        chord=w_cfg.chord * 0.0254,
        N=w_cfg.N,
        aileron_span=w_cfg.aileron_span * 0.0254,
        rho=flow.density,
        airfoil=airfoil,
        device=device
    )
    
    instantiated_wings.append(solver)
    w_positions.append(torch.tensor(w_cfg.position, device=device) * 0.0254)

    w_orientations.append(get_rotation_matrix(w_cfg.orientation, device=device))

wing_manager = WingLoads(instantiated_wings, w_positions, w_orientations, device=device)

alpha_list = [-2.2,0.4,2.2,4.1,5.9,6,7,8,9,10]
for alpha in alpha_list:
    alpha = np.deg2rad(alpha)
    vinf = 14.6
    v1 = vinf*np.cos(alpha)
    v3 = vinf*np.sin(alpha)
    V_body = torch.tensor([-v1,0.0,v3], dtype=torch.float32)
    v1 = 0
    v2 = 0
    pqr_body = torch.tensor([0.0,0.0,0.0])
    delta = -10.0

    F_net, M_net = wing_manager.compute_wing_loads(V_body, pqr_body, v1, v2, delta)
    print(F_net, M_net)