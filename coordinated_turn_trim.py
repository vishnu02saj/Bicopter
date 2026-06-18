import argparse
import numpy as np
import torch
import pybullet as p
import csv
from pathlib import Path
from scipy.optimize import minimize, differential_evolution

# Custom Aero Imports (Assuming same structure as your previous files)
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
    parser = argparse.ArgumentParser(description="Coordinated Turn Speed Sweep (6-DoF: Pitch + Roll + Mixer + BankMaster)")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
    return parser.parse_args()

def get_rotation_matrix(euler_deg, device):
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)

def compute_turn_residuals(x, V, R, vehicle, device):
    # x = [Pitch_rad, Roll_rad, Mean_RPM, Pitch_Diff, Roll_Diff, Bank_Master]
    # Yaw_Diff and Ailerons are now derived from Bank_Master (x[5])

    pitch_rad = x[0] 
    roll_rad = x[1]  
    yaw_rad = 0.0
    
    # 1. KINEMATICS (FLU System: +90 Pitch is Forward Flight)
    psi_dot = V / R
    p_body =  psi_dot * np.sin(pitch_rad)
    q_body =  psi_dot * np.sin(roll_rad) * np.cos(pitch_rad)
    r_body =  psi_dot * np.cos(roll_rad) * np.cos(pitch_rad)
    pqr_body = torch.tensor([p_body, q_body, r_body], device=device, dtype=torch.float32)

    # 2. SHARED CONTROL SPLIT (Bank Master)
    bank_master = x[5]
    # Scaling: bank_master [-2, 2] -> Ailerons +/- 20 deg, Yaw_Diff +/- 2000 RPM
    aileron_deg = bank_master * 0.5 * 20.0
    w_yaw = (bank_master * 0.5) * 1000.0 
    
    
    # CONTROL SURFACES (Opposing for Roll)
    deltas_val = [aileron_deg, -aileron_deg, aileron_deg, -aileron_deg] 
    deltas = torch.tensor(deltas_val, device=device, dtype=torch.float32)
    
    # 3. MIXER
    w_mean = x[2] * 1000.0
    w_pitch = x[3] * 1000.0
    w_roll = x[4] * 1000.0
    # w_yaw is derived from bank_master
    
    w0 = w_mean - w_pitch + w_roll + w_yaw  
    w1 = w_mean - w_pitch - w_roll - w_yaw  
    w2 = w_mean + w_pitch + w_roll - w_yaw  
    w3 = w_mean + w_pitch - w_roll + w_yaw  
    
    Omegas = np.array([w0, w1, w2, w3]) * 2 * np.pi / 60
    Omega_list = torch.tensor(Omegas, device=device, dtype=torch.float32)
    
    V_wind_body = torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float32)

    # 4. ORIENTATION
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

def turn_objective(x, V, R, vehicle, device):
    res = compute_turn_residuals(x, V, R, vehicle, device)
    return sum(r**2 for r in res)

def iteration_callback(x, V, R, vehicle, device):
    res = compute_turn_residuals(x, V, R, vehicle, device)
    cost = sum(r**2 for r in res)
    pitch_deg = np.degrees(x[0])
    roll_deg = np.degrees(x[1])
    ail_deg = x[5] * 0.5 * 20.0
    print(f"   -> [V: {V:4.1f}] Pitch: {pitch_deg:5.1f}° | Roll: {roll_deg:5.1f}° | Ail: {ail_deg:5.1f}° | RPM_M: {x[2]:.2f} | Err: {cost:.4f}")

def main():
    args = parse_args()
    vehicle_cfg, flow, rotors_cfg, wings_cfg, fuselages, sim = load_structured_config(args.config)
    
    device = sim.device
    dtype = torch.float32 
    cg = torch.tensor(vehicle_cfg.cg, device=device, dtype=dtype)
    IN_TO_M = 0.0254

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

    print("\nStarting Coordinated Turn Sweep (Bank Master Control)...")
    print("=" * 95)

    R_target = 50.0 
    speeds_to_test = [17.0]

    # Initial Guess (6 variables)
    x0 = np.array([
        np.radians(80.0),  # 0: Pitch
        np.radians(20.0),  # 1: Roll
        4.0,               # 2: Mean RPM (kRPM)
        0.0,               # 3: Pitch Diff
        0.0,               # 4: Roll Diff
        0.0                # 5: Bank Master
    ])

    bounds = [
        (np.radians(70.0), np.radians(95.0)), 
        (np.radians(0.0), np.radians(60.0)),  
        (1.0, 8.0),   
        (-2.0, 2.0),  
        (-2.0, 2.0),  
        (-2.0, 2.0)   # Bank Master Limits
    ]
    
    csv_filename = "coordinated_turn_trim_curve.csv"
    with open(csv_filename, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "V_target_(m/s)", "Turn_Radius_(m)", "Pitch_(deg)", "Roll_(deg)", "Cost_Error", 
            "Mean_RPM", "Pitch_Diff", "Roll_Diff", "Yaw_Diff", 
            "Motor_0_RPM", "Motor_1_RPM", "Motor_2_RPM", "Motor_3_RPM", 
            "Delta_Ail_(deg)"
        ])

        for V in speeds_to_test:
            print(f"\n--- Optimizing for V = {V} m/s, R = {R_target} m ---")
            
            res = minimize(
                turn_objective,
                x0,
                args=(V, R_target, vehicle, device),
                method='Powell',
                bounds=bounds,
                callback=lambda x: iteration_callback(x, V, R_target, vehicle, device),
                options={'disp': False, 'maxiter': 1000, 'xtol': 1e-2, 'tol': 1e-2, 'eps': 1e-3}  
            )

            if res.success and res.fun < 1e-1: # Tightened success criteria
                pitch_deg = np.degrees(res.x[0])
                roll_deg = np.degrees(res.x[1])
                w_mean, w_pitch, w_roll = res.x[2]*1000, res.x[3]*1000, res.x[4]*1000
                w_yaw = (res.x[5] * 0.5) * 2000.0
                ail_deg = res.x[5] * 0.5 * 20.0
                
                # Calculate individual RPMs for CSV
                w_vals = [
                    w_mean - w_pitch + w_roll + w_yaw,
                    w_mean - w_pitch - w_roll - w_yaw,
                    w_mean + w_pitch + w_roll - w_yaw,
                    w_mean + w_pitch - w_roll + w_yaw
                ]
                
                print(f"SUCCESS | Pitch: {pitch_deg:5.2f}° | Roll: {roll_deg:5.2f}° | Cost: {res.fun:8.4f}")
                
                writer.writerow([
                    round(V, 1), round(R_target, 1), round(pitch_deg, 2), round(roll_deg, 2), round(res.fun, 6),
                    round(w_mean, 0), round(w_pitch, 0), round(w_roll, 0), round(w_yaw, 0),
                    *[round(w, 0) for w in w_vals], round(ail_deg, 2)
                ])
                x0 = res.x # Warm start
            else:
                print(f"FAILED | Cost: {res.fun:.4f}")
                # Don't break here, try next speed


if __name__ == "__main__":
    main()                