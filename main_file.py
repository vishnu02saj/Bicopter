import argparse
import numpy as np
import pandas as pd
import torch
import pybullet as p
import pybullet_data
from pathlib import Path

# Custom Aero Imports
from config.loader import load_structured_config
from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT
from aero.LLT import WingLLT
from aero.rotor_loads import RotorLoads
from aero.wing_loads import WingLoads
from aero.fuselage_loads import FlatPlateFuselage, FuselageLoads
from vehicle_load_new import VehicleDynamics

def parse_args():
    parser = argparse.ArgumentParser(description="Quadrotor Biplane Simulator")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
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

    # ---------------------------------------------------------
    # 1. SETUP AERO SOLVERS
    # ---------------------------------------------------------
    instantiated_rotors = []
    r_positions, r_orientations, r_rotations = [], [], []

    for r_cfg in rotors_cfg:
        geom = PropellerGeometry(f"aero/propeller/{r_cfg.geometry}", Nr=r_cfg.Nbet)
        af1 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_1}")
        af2 = AirfoilData(f"aero/airfoils/{r_cfg.airfoil_2}")
        
        solver = RotorBEMT(
            geom, af1, af2, 
            r_cfg.r_cut * IN_TO_M, r_cfg.r_trans1 * IN_TO_M, r_cfg.r_trans2 * IN_TO_M,
            r_cfg.B, r_cfg.Npsi
        )
        
        instantiated_rotors.append(solver)
        pos = (torch.tensor(r_cfg.position, device=device, dtype=dtype) - cg) * IN_TO_M
        r_positions.append(pos)
        r_orientations.append(get_rotation_matrix(r_cfg.orientation, device=device))
        r_rotations.append(torch.tensor(r_cfg.rotation, device=device, dtype=dtype))

    rotor_manager = RotorLoads(instantiated_rotors, r_positions, r_orientations, r_rotations, device=device)

   # ---------------------------------------------------------
    # RESTORED WING SETUP
    # ---------------------------------------------------------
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
        instantiated_wings, w_positions, w_orientations, w_params, device=device
    )

    # ---------------------------------------------------------
    # RESTORED FUSELAGE SETUP
    # ---------------------------------------------------------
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
        instantiated_fuselages, f_positions, f_orientations, device=device
    )

    vehicle = VehicleDynamics(vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=device)

    vehicle = VehicleDynamics(vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=device)

    # ---------------------------------------------------------
    # 2. SETUP PYBULLET PHYSICS
    # ---------------------------------------------------------
    physicsClient = p.connect(p.DIRECT) # Change to p.GUI to watch it fly!
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    dt = sim.dt
    p.setTimeStep(dt)

    # Define Initial Conditions
    initial_pos = [0.0, 0.0, 10.0]  # Starting 10 meters in the air
    initial_euler = [0.0, 0.0, 0.0] # Roll, Pitch, Yaw in radians
    initial_quat = p.getQuaternionFromEuler(initial_euler)
    
    # Create a generic rigid body in PyBullet to represent the drone
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.2, 0.2, 0.1])
    drone_body = p.createMultiBody(
        baseMass=vehicle.mass,
        baseCollisionShapeIndex=col_id,
        basePosition=initial_pos,
        baseOrientation=initial_quat
    )

    # Extract Diagonal Inertia (PyBullet uses diagonal inertia [Ixx, Iyy, Izz])
    inertia_flat = vehicle_cfg.inertia
    p.changeDynamics(drone_body, -1, localInertiaDiagonal=[inertia_flat[0], inertia_flat[4], inertia_flat[8]])

    # Optionally set initial velocity (defaults to zero)
    p.resetBaseVelocity(drone_body, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])

    # ---------------------------------------------------------
    # 3. FORWARD SIMULATION LOOP
    # ---------------------------------------------------------
    results = []
    
    t = 0.0
    t_end = 10.0 # Run simulation for 10 seconds

    while t <= t_end:
        # A. Read True Current State from PyBullet
        pos, quat = p.getBasePositionAndOrientation(drone_body)
        lin_vel_world, ang_vel_world = p.getBaseVelocity(drone_body)

        # B. Convert World Velocities to Body Frame
        R_b2w = torch.tensor(p.getMatrixFromQuaternion(quat), device=device, dtype=dtype).view(3, 3)
        R_w2b = R_b2w.t()
        
        V_world = torch.tensor(lin_vel_world, device=device, dtype=dtype)
        pqr_world = torch.tensor(ang_vel_world, device=device, dtype=dtype)
        
        V_body = torch.matmul(R_w2b, V_world)
        pqr_body = torch.matmul(R_w2b, pqr_world)

        # C. Define Control Inputs for this timestep
        V_wind_body = torch.tensor([0, 0, 0], device=device, dtype=dtype)   
        
        # Hardcode RPMs here! You will need to find the RPM that balances gravity.
        rpm_prop1 = 4500.0
        rpm_prop0 = 4500.0 
        Omega_list = torch.tensor([rpm_prop1, rpm_prop0], device=device, dtype=dtype) * (2 * np.pi / 60)
        
        deltas = torch.zeros(4, device=device, dtype=dtype)

        # D. Calculate Aerodynamic Forces
        F_aero, M_aero = vehicle.compute_aero_loads(
            V_body, pqr_body, Omega_list, deltas, V_wind_body
        )

        # E. Apply Forces to PyBullet Body
        p.applyExternalForce(drone_body, -1, forceObj=F_aero.tolist(), posObj=[0, 0, 0], flags=p.LINK_FRAME)
        p.applyExternalTorque(drone_body, -1, torqueObj=M_aero.tolist(), flags=p.LINK_FRAME)

        # F. Step the physics engine forward one 'dt'
        p.stepSimulation()

        # G. Log Results (Removed true CSV references)
        results.append({
            't': t,
            'x': pos[0], 'y': pos[1], 'z': pos[2],
            'u_body': V_body[0].item(), 'v_body': V_body[1].item(), 'w_body': V_body[2].item(),
            'p_body': pqr_body[0].item(), 'q_body': pqr_body[1].item(), 'r_body': pqr_body[2].item()
        })
        
        #if round(t, 3) % 1.0 == 0:  # Print once per second
        print(f"Time: {t:.3f}s | Altitude: {pos[2]:.2f}m | Z-Vel: {V_body[2]:.2f}m/s")
            
        t += dt

    p.disconnect()
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Forward simulation results saved to {args.output}")

if __name__ == "__main__":
    main()