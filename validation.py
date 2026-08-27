import argparse
import numpy as np
import pandas as pd
import torch
import pybullet as p
from pathlib import Path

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
from vehicle_load_validation import VehicleDynamics

def parse_args():
    parser = argparse.ArgumentParser(description="Quadrotor Biplane Simulator")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
    parser.add_argument("--csv", type=str, required=True, help="Path to initial conditions CSV")
    parser.add_argument("--output", type=str, default="sim_results.csv", help="Output filename")
    return parser.parse_args()

def get_rotation_matrix(euler_deg, device):
    """Converts Euler angles (deg) to a 3x3 rotation matrix tensor."""
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)

def main():
    args = parse_args()
    vehicle_cfg, flow, rotors_cfg, wings_cfg, fuselages, sim = load_structured_config(args.config)
    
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
        
        # solver = RotorBEMT(
        #     geom, af1, af2, 
        #     r_cfg.r_cut * IN_TO_M, 
        #     r_cfg.r_trans1 * IN_TO_M, 
        #     r_cfg.r_trans2 * IN_TO_M,
        #     r_cfg.B,
        #     r_cfg.Npsi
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
        device=device
    )

    instantiated_wings = []
    w_positions = []
    w_orientations = []
    w_params = []


    for w_cfg in wings_cfg:
        af = AirfoilData(f"aero/airfoils/{w_cfg.airfoil}")
        
        solver = WingLLT(
            span=w_cfg.span * IN_TO_M,
            chord=w_cfg.chord * IN_TO_M,
            N=w_cfg.N,
            aileron_span=w_cfg.aileron_span * IN_TO_M,
            rho=flow.density,
            airfoil=af,
            device=device
        )
        
        instantiated_wings.append(solver)
        w_positions.append((torch.tensor(w_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M)
        w_orientations.append(get_rotation_matrix(w_cfg.orientation, device=device))
        
        w_params.append({
            'prop_y': abs(rotors_cfg[0].position[1]) * IN_TO_M,
            'prop_dia': (rotors_cfg[0].diameter) * IN_TO_M
        })

    wing_manager = WingLoads(
        instantiated_wings, 
        w_positions, 
        w_orientations,
        w_params, 
        device=device
    )

    instantiated_fuselages = []
    f_positions = []
    f_orientations = []

    for f_cfg in fuselages:
        fuse_model = FlatPlateFuselage(
            area=f_cfg.area * (IN_TO_M**2), 
            length=f_cfg.length * IN_TO_M,
            rho=flow.density,
            device=device
        )
        instantiated_fuselages.append(fuse_model)
        
        pos = (torch.tensor(f_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M
        f_positions.append(pos)
        f_orientations.append(get_rotation_matrix(f_cfg.orientation, device=device))

    fuse_manager = FuselageLoads(
        instantiated_fuselages, 
        f_positions, 
        f_orientations, 
        device=device
    )

    vehicle = VehicleDynamics(vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=device)

    df = pd.read_csv(args.csv)
    results = []
    
    for _, row in df.iterrows():
        if row.t>150:  #320,190, 190    
            V_body = torch.tensor([0, 0, 0], device=sim.device, dtype=torch.float32)
            pqr_body = torch.tensor([row.p, 0, 0], device=sim.device, dtype=torch.float32)
            V_wind_body = torch.tensor([0, 0, 0], device=sim.device, dtype=torch.float32)   
            Omega_list = np.array([row.omega1, row.omega0]) * 2*np.pi/60
            deltas = torch.tensor([0, 0, 0, 0], device=sim.device)
            quat_world = [row.qx, row.qy, row.qz, row.qw]
            mat = p.getMatrixFromQuaternion(quat_world)
            R_b2w = torch.tensor(mat, device=device, dtype=dtype).view(3, 3)
            R_w2b = R_b2w.t()

            accel_lin, accel_ang, F_net, M_net = vehicle.compute_accelerations(
                V_body, pqr_body, Omega_list, deltas, R_w2b, V_wind_body
            )

            results.append({
                't': row.t,
                'ax_pred': accel_lin[0].item(), 'ay_pred': accel_lin[1].item(), 'az_pred': accel_lin[2].item(),
                'alpha_p_pred': accel_ang[0].item(), 'alpha_q_pred': accel_ang[1].item(), 'alpha_r_pred': accel_ang[2].item(),
                'ax_true': row.ax, 'ay_true': row.ay, 'az_true': row.az,
                'alpha_p_true': row.alpha_p, 'alpha_q_true': row.alpha_q, 'alpha_r_true': row.alpha_r
            })
            print(row.t)
        if row.t>220: #420,270, 280
            break

    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Validation results saved to {args.output}")

if __name__ == "__main__":
    main()    