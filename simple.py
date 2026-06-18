import argparse
import numpy as np
import torch
import pybullet as p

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

def run_dynamic_simulation(vehicle, device, trim_state, initial_state, dt=0.01, t_max=10.0):
    # 1. Unpack Initial States
    V_body = initial_state['V_body'].clone()       
    pqr_body = initial_state['pqr_body'].clone()   
    euler_rad = list(initial_state['euler_rad'])   
    
    # 2. Unpack Target Trim States
    target_pitch = trim_state['pitch']
    target_roll = trim_state['roll']
    target_bank_master = trim_state['bank_master']
    target_mean_rpm = trim_state['mean_rpm']
    
    # PID State Variables
    int_err_pitch, prev_err_pitch = 0.0, 0.0
    int_err_roll, prev_err_roll = 0.0, 0.0
    
    # Tuning Gains (Set your Kp, Ki, Kd here)
    kp_p, ki_p, kd_p = 0.5, 0.0, 0.05
    kp_r, ki_r, kd_r = 0.5, 0.0, 0.05
    
    # 3. Setup Logging (Added accelerations)
    history = {
        'time': [], 
        'actual_pitch': [], 'target_pitch': [], 
        'actual_roll': [],  'target_roll': [],
        'actual_p': [], 'actual_q': [], 'actual_r': [],
        'cmd_pitch_diff': [], 'cmd_bank_master': [],
        'accel_lin_x': [], 'accel_lin_y': [], 'accel_lin_z': [],
        'accel_ang_x': [], 'accel_ang_y': [], 'accel_ang_z': []
    }
    
    t = 0.0
    while t < t_max:
        # --- A. SENSOR / STATE ESTIMATION ---
        quat = p.getQuaternionFromEuler(euler_rad)
        R_b2w = torch.tensor(p.getMatrixFromQuaternion(quat), device=device, dtype=torch.float32).view(3, 3)
        R_w2b = R_b2w.t()
        
        current_roll = euler_rad[0]
        current_pitch = euler_rad[1]
        
        # --- B. FLIGHT CONTROLLER (Full PID) ---
        # 1. Pitch PID
        err_pitch = target_pitch - current_pitch
        int_err_pitch += err_pitch * dt
        der_err_pitch = (err_pitch - prev_err_pitch) / dt
        prev_err_pitch = err_pitch
        
        cmd_pitch_diff = (kp_p * err_pitch) + (ki_p * int_err_pitch) + (kd_p * der_err_pitch)
        
        # 2. Roll/Bank Master PID
        err_roll = target_roll - current_roll
        int_err_roll += err_roll * dt
        der_err_roll = (err_roll - prev_err_roll) / dt
        prev_err_roll = err_roll
        
        # Trim baseline + PID feedback
        cmd_bank_master = target_bank_master + (kp_r * err_roll) + (ki_r * int_err_roll) + (kd_r * der_err_roll)
        
        # Limiters
        cmd_bank_master = np.clip(cmd_bank_master, -2.0, 2.0)
        cmd_pitch_diff = np.clip(cmd_pitch_diff, -2.0, 2.0)
        
        # --- C. MIXER ---
        aileron_rad = np.radians(cmd_bank_master * 0.5 * 20.0)
        w_yaw = (cmd_bank_master * 0.5) * 2000.0
        w_pitch = cmd_pitch_diff * 1000.0
        w_mean = target_mean_rpm * 1000.0
        
        w0 = w_mean - w_pitch + w_yaw  
        w1 = w_mean - w_pitch - w_yaw  
        w2 = w_mean + w_pitch - w_yaw  
        w3 = w_mean + w_pitch + w_yaw  
        
        Omegas = torch.tensor([w0, w1, w2, w3], device=device, dtype=torch.float32) * 2 * np.pi / 60
        deltas = torch.tensor([aileron_rad, -aileron_rad, aileron_rad, -aileron_rad], device=device, dtype=torch.float32)
        V_wind_body = torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float32)

        # --- D. PHYSICS ENGINE ---
        with torch.no_grad():
            accel_lin, accel_ang, F_net, M_net = vehicle.compute_accelerations(
                V_body, pqr_body, Omegas, deltas, R_w2b, V_wind_body
            )
        
        # --- E. LOG DATA ---
        history['time'].append(t)
        history['actual_pitch'].append(np.degrees(current_pitch))
        history['target_pitch'].append(np.degrees(target_pitch))
        history['actual_roll'].append(np.degrees(current_roll))
        history['target_roll'].append(np.degrees(target_roll))
        history['actual_p'].append(pqr_body[0].item())
        history['actual_q'].append(pqr_body[1].item())
        history['actual_r'].append(pqr_body[2].item())
        history['cmd_pitch_diff'].append(cmd_pitch_diff)
        history['cmd_bank_master'].append(cmd_bank_master)
        
        # Log Accelerations
        history['accel_lin_x'].append(accel_lin[0].item())
        history['accel_lin_y'].append(accel_lin[1].item())
        history['accel_lin_z'].append(accel_lin[2].item())
        history['accel_ang_x'].append(accel_ang[0].item())
        history['accel_ang_y'].append(accel_ang[1].item())
        history['accel_ang_z'].append(accel_ang[2].item())
        
        # --- F. TIME INTEGRATION ---
        V_body += accel_lin * dt
        pqr_body += accel_ang * dt
        
        euler_rad[0] += pqr_body[0].item() * dt 
        euler_rad[1] += pqr_body[1].item() * dt 
        euler_rad[2] += pqr_body[2].item() * dt 
        
        t += dt

    return history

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

    # ... (rest of your main function above)
    # 4. Vehicle
    vehicle = VehicleDynamics(vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=device)

    print("\nVehicle built. Setting up dynamic simulation...")

    # 5. Define Trim State (Plug in the exact values from your CSV success)
    # Example values for V=17.0
    trim_state = {
        'pitch': np.radians(83.8),       # The trim pitch you found
        'roll': np.radians(39.5),        # The trim roll you found
        'bank_master': 0.125,            # Whatever bank_master gave your required aileron/yaw
        'mean_rpm': 4.20                 # Trim mean RPM in kRPM
    }

    # 6. Define Initial State (Starting straight, level, and fast)
    initial_state = {
        'V_body': torch.tensor([17.0, 0.0, 0.0], device=device, dtype=dtype),
        'pqr_body': torch.tensor([0.0, 0.0, 0.0], device=device, dtype=dtype),
        'euler_rad': [0.0, np.radians(90.0), 0.0] # [Roll, Pitch, Yaw]
    }

    print("Running simulation for 10 seconds...")
    history = run_dynamic_simulation(vehicle, device, trim_state, initial_state, dt=0.01, t_max=10.0)
    print("Simulation complete! Plotting results...")

    # 7. Plotting the results
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 1, figsize=(10, 12))

    # Plot Roll
    axs[0].plot(history['time'], history['actual_roll'], label='Actual Roll', color='blue')
    axs[0].plot(history['time'], history['target_roll'], label='Target Roll (Trim)', color='red', linestyle='--')
    axs[0].set_ylabel("Roll (deg)")
    axs[0].set_title("Roll Tracking")
    axs[0].legend()
    axs[0].grid(True)

    # Plot Pitch
    axs[1].plot(history['time'], history['actual_pitch'], label='Actual Pitch', color='green')
    axs[1].plot(history['time'], history['target_pitch'], label='Target Pitch (Trim)', color='red', linestyle='--')
    axs[1].set_ylabel("Pitch (deg)")
    axs[1].set_title("Pitch Tracking")
    axs[1].legend()
    axs[1].grid(True)

    # Plot Control Outputs
    axs[2].plot(history['time'], history['cmd_bank_master'], label='Bank Master Cmd', color='purple')
    axs[2].plot(history['time'], history['cmd_pitch_diff'], label='Pitch Diff Cmd', color='orange')
    axs[2].set_ylabel("Control Command")
    axs[2].set_xlabel("Time (s)")
    axs[2].set_title("Controller Outputs")
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()