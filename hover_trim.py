import argparse
import numpy as np
import torch
import pybullet as p
from pathlib import Path
from scipy.optimize import minimize

# Custom Aero Imports
from config.loader import load_structured_config
from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT
from aero.LLT import WingLLT
from aero.rotor_loads import RotorLoads
from aero.wing_loads import WingLoads
from aero.fuselage_loads import FlatPlateFuselage, FuselageLoads
from vehicle_load import VehicleDynamics

def parse_args():
    parser = argparse.ArgumentParser(description="Hover Trim Optimizer (5-DoF: Pitch + Mixer)")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
    return parser.parse_args()

def get_rotation_matrix(euler_deg, device):
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)

def compute_trim_residuals(x, vehicle, device):
    # x = [Pitch_rad, Mean_RPM, Pitch_Diff, Roll_Diff, Yaw_Diff]
    
    V = 0.0
    pitch_rad = x[0] # Let the optimizer find the exact hover pitch!
    roll_rad = 0.0   # Locked perfectly vertical laterally
    yaw_rad = 0.0    # Locked heading
    deltas_val = [0.0, 0.0, 0.0, 0.0] # Ailerons neutral
    
    # MIXER
    w_mean = x[1] * 1000.0
    w_pitch = x[2] * 1000.0
    w_roll = x[3] * 1000.0
    w_yaw = x[4] * 1000.0
    
    w0 = w_mean - w_pitch + w_roll + w_yaw  
    w1 = w_mean - w_pitch - w_roll - w_yaw  
    w2 = w_mean + w_pitch + w_roll - w_yaw  
    w3 = w_mean + w_pitch - w_roll + w_yaw  
    
    Omegas = np.array([w0, w1, w2, w3]) * 2 * np.pi / 60
    
    Omega_list = torch.tensor(Omegas, device=device, dtype=torch.float32)
    deltas = torch.tensor(deltas_val, device=device, dtype=torch.float32)
    pqr_body = torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float32)
    V_wind_body = torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float32)

    quat_world = p.getQuaternionFromEuler([roll_rad, pitch_rad, yaw_rad])
    mat = p.getMatrixFromQuaternion(quat_world)
    R_b2w = torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)
    R_w2b = R_b2w.t()

    V_world = torch.tensor([V, 0.0, 0.0], device=device, dtype=torch.float32)
    V_body = R_w2b @ V_world

    with torch.no_grad():
        accel_lin, accel_ang, F_net, M_net = vehicle.compute_accelerations(
            V_body, pqr_body, Omega_list, deltas, R_w2b, V_wind_body
        )

    return [
        accel_lin[0].item(), accel_lin[1].item(), accel_lin[2].item(),
        accel_ang[0].item(), accel_ang[1].item(), accel_ang[2].item()
    ]

def hover_objective(x, vehicle, device):
    res = compute_trim_residuals(x, vehicle, device)
    cost = sum(r**2 for r in res)
    return cost

def iteration_callback(x, vehicle, device):
    res = compute_trim_residuals(x, vehicle, device)
    cost = sum(r**2 for r in res)
    pitch_deg = np.degrees(x[0])
    print(f"Pitch: {pitch_deg:5.1f}° | RPM:[M:{x[1]:.2f} P:{x[2]:.2f} R:{x[3]:.2f} Y:{x[4]:.2f}] | "
          f"Err: {cost:.2f} | az:{res[2]:.1f} p:{res[3]:.1f} q:{res[4]:.1f} r:{res[5]:.1f}")

def main():
    args = parse_args()
    vehicle_cfg, flow, rotors_cfg, wings_cfg, fuselages, sim = load_structured_config(args.config)
    
    device = sim.device
    dtype = torch.float32 
    cg = torch.tensor(vehicle_cfg.cg, device=device, dtype=dtype)
    IN_TO_M = 0.0254

    # 1. Rotors
    instantiated_rotors, r_positions, r_orientations, r_rotations = [], [], [], []
    for r_cfg in rotors_cfg:
        geom = PropellerGeometry(f"aero/propeller/{r_cfg.geometry}", Nr=r_cfg.Nbet)
        af1 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_1}")
        af2 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_2}")
        solver = RotorBEMT(geom, af1, af2, r_cfg.r_cut * IN_TO_M, r_cfg.r_trans1 * IN_TO_M, r_cfg.r_trans2 * IN_TO_M, r_cfg.B, r_cfg.Npsi)
        instantiated_rotors.append(solver)
        pos = (torch.tensor(r_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M
        r_positions.append(pos)
        r_orientations.append(get_rotation_matrix(r_cfg.orientation, device=device))
        r_rotations.append(torch.tensor(r_cfg.rotation, device=device, dtype=dtype))

    rotor_manager = RotorLoads(rotors=instantiated_rotors, positions=r_positions, orientations=r_orientations, rotations=r_rotations, device=device)

    # 2. Wings
    instantiated_wings, w_positions, w_orientations, w_params = [], [], [], []
    for w_cfg in wings_cfg:
        af = AirfoilData(f"aero/airfoils/{w_cfg.airfoil}")
        solver = WingLLT(span=w_cfg.span * IN_TO_M, chord=w_cfg.chord * IN_TO_M, N=w_cfg.N, aileron_span=w_cfg.aileron_span * IN_TO_M, rho=flow.density, airfoil=af, device=device)
        instantiated_wings.append(solver)
        w_positions.append((torch.tensor(w_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M)
        w_orientations.append(get_rotation_matrix(w_cfg.orientation, device=device))
        w_params.append({'prop_y': abs(rotors_cfg[0].position[1]) * IN_TO_M, 'prop_dia': (rotors_cfg[0].diameter) * IN_TO_M})

    wing_manager = WingLoads(instantiated_wings, w_positions, w_orientations, w_params, device=device)

    # 3. Fuselages
    instantiated_fuselages, f_positions, f_orientations = [], [], []
    for f_cfg in fuselages:
        fuse_model = FlatPlateFuselage(area=f_cfg.area * (IN_TO_M**2), length=f_cfg.length * IN_TO_M, rho=flow.density, device=device)
        instantiated_fuselages.append(fuse_model)
        pos = (torch.tensor(f_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M
        f_positions.append(pos)
        f_orientations.append(get_rotation_matrix(f_cfg.orientation, device=device))

    fuse_manager = FuselageLoads(instantiated_fuselages, f_positions, f_orientations, device=device)
    
    # 4. Vehicle
    vehicle = VehicleDynamics(vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=device)

    print("Starting 5-DoF Hover Trim Optimization (Pitch + Mixer)...")

    # Initial Guess
    x0 = np.array([
        np.radians(0.0), # 0: Pitch Guess (Nose pointed up)
        4.0,               # 1: Mean RPM (scaled by 1000)
        0.0,               # 2: Pitch Differential
        0.0,               # 3: Roll Differential
        0.0                # 4: Yaw Differential
    ])

    # Bounds
    bounds = [
        (np.radians(-45.0), np.radians(45.0)), # Pitch bounded around vertical
        (1.0, 8.0),   # Mean RPM limits (1k to 8k)
        (-2.0, 2.0),  # Pitch Diff limits
        (-2.0, 2.0),  # Roll Diff limits
        (-2.0, 2.0)   # Yaw Diff limits
    ]

    # Switched back to L-BFGS-B since the gradient is smoother with pitch included
    res = minimize(
        hover_objective,
        x0,
        args=(vehicle, device),
        method='L-BFGS-B',
        bounds=bounds,
        callback=lambda x: iteration_callback(x, vehicle, device),
        options={'disp': True, 'maxiter': 500, 'eps': 1e-3} 
    )

    if res.success or res.fun < 1e-2:
        print("\n--- HOVER TRIM SUCCESSFUL ---")
        print(f"Final Error (Sum of Sq Accel): {res.fun:.6f}")
        
        print("\nHover Attitude:")
        print(f"Pitch: {np.degrees(res.x[0]):.2f}° | Roll: 0.0° | Yaw: 0.0°")
        
        print("\nMixer Outputs:")
        print(f"Mean RPM:       {res.x[1]*1000:.0f}")
        print(f"Pitch Diff RPM: {res.x[2]*1000:.0f}")
        print(f"Roll Diff RPM:  {res.x[3]*1000:.0f}")
        print(f"Yaw Diff RPM:   {res.x[4]*1000:.0f}")
        
        # Calculate individual motor RPMs
        w0 = (res.x[1] - res.x[2] + res.x[3] + res.x[4]) * 1000
        w1 = (res.x[1] - res.x[2] - res.x[3] - res.x[4]) * 1000
        w2 = (res.x[1] + res.x[2] + res.x[3] - res.x[4]) * 1000
        w3 = (res.x[1] + res.x[2] - res.x[3] + res.x[4]) * 1000
        print("\nIndividual Motor RPMs:")
        print(f"Motor 0: {w0:.0f} | Motor 1: {w1:.0f} | Motor 2: {w2:.0f} | Motor 3: {w3:.0f}")
    else:
        print("\n--- OPTIMIZATION FAILED ---")
        print(res.message)

if __name__ == "__main__":
    main()