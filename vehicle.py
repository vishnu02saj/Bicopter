#!/usr/bin/env python3
import os
# Force OpenGL 3.3 and GLSL 1.50 override BEFORE importing pybullet
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["MESA_GLSL_VERSION_OVERRIDE"] = "150"

import time
import math
import argparse
import json

import numpy as np
import torch
import pybullet as p
import pybullet_data

# Custom Aero Imports
from config.loader import load_structured_config
from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.simple_rotor import SimpleRotor
from aero.BEMT import RotorBEMT
from aero.LLT import WingLLT
from aero.rotor_loads import RotorLoads
from aero.wing_loads import WingLoads
from aero.fuselage_loads import FlatPlateFuselage, FuselageLoads
from vehicle_load import VehicleDynamics


def parse_args():
    parser = argparse.ArgumentParser(description="Bicopter PyBullet Simulator (vehicle wrapper)")
    parser.add_argument("--config", type=str, required=True, help="Path to aircraft YAML")
    return parser.parse_args()


def get_rotation_matrix(euler_deg, device):
    euler_rad = [np.radians(a) for a in euler_deg]
    quat = p.getQuaternionFromEuler(euler_rad)
    mat = p.getMatrixFromQuaternion(quat)
    return torch.tensor(mat, device=device, dtype=torch.float32).view(3, 3)


def build_managers(rotors_cfg, wings_cfg, fuselages, flow, cg, device, dtype):
    IN_TO_M = 0.0254

    # Rotors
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

    # Wings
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

    # Fuselages
    instantiated_fuselages, f_positions, f_orientations = [], [], []
    for f_cfg in fuselages:
        fuse_model = FlatPlateFuselage(
            area=f_cfg.area * (IN_TO_M ** 2),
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


class BicopterSim:

    def __init__(self, config_path):
        self.config_path = config_path

        self.vehicle_cfg, self.flow, self.rotors_cfg, self.wings_cfg, self.fuselages, self.sim_cfg = \
            load_structured_config(config_path)
        self.device = self.sim_cfg.device
        self.dtype = torch.float32
        self.cg = torch.tensor(self.vehicle_cfg.cg, device=self.device, dtype=self.dtype)
        self.dt = self.sim_cfg.dt
        self.use_gui = self.sim_cfg.gui

        # Aero managers [2]
        rotor_manager, wing_manager, fuse_manager = build_managers(
            self.rotors_cfg, self.wings_cfg, self.fuselages,
            self.flow, self.cg, self.device, self.dtype
        )
        self.vehicle = VehicleDynamics(
            self.vehicle_cfg, rotor_manager, wing_manager, fuse_manager, device=self.device
        )

        # PyBullet setup [2]
        if self.use_gui or self.sim_cfg.gui:
            cid = p.connect(p.GUI)
            if cid < 0:
                print("GUI connect failed, falling back to DIRECT")
                cid = p.connect(p.DIRECT)
        else:
            cid = p.connect(p.DIRECT)

        if cid < 0:
            raise RuntimeError("PyBullet connection failed.")

        print(f"PyBullet connected with id={cid}")
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -self.sim_cfg.gravity)
        p.setTimeStep(self.dt)

        try:
            p.loadURDF("plane.urdf")
        except Exception as e:
            print("Error loading plane.urdf:", e)

        # Rigid body with inertia [2]
        I = self.vehicle_cfg.inertia
        Ixx, Iyy, Izz = I[0], I[4], I[8]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.05])
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.4, 0.4, 0.05],
            rgbaColor=[0.2, 0.4, 0.9, 1],
        )
        start_pos = [0, 0, 2.0]
        self.body = p.createMultiBody(
            baseMass=self.vehicle_cfg.mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=start_pos,
        )
        p.changeDynamics(self.body, -1, localInertiaDiagonal=[Ixx, Iyy, Izz])

        # State
        self.time_now = 0.0
        self.last_velocity_body = None
        self.V_wind_body = torch.zeros(3, device=self.device, dtype=self.dtype)

        # Control state (from PWM)
        self.Omega_list = np.array([0.0, 0.0])  # rotor angular speeds (rad/s)
        self.deltas = torch.zeros(4, device=self.device, dtype=self.dtype)

    def reset(self):
        """Reset position, orientation, and internal state."""
        p.resetBasePositionAndOrientation(self.body, [0, 0, 2.0], [0, 0, 0, 1])
        p.resetBaseVelocity(self.body, [0, 0, 0], [0, 0, 0])
        self.time_now = 0.0
        self.last_velocity_body = None

    def pwm_to_controls(self, pwm):
        """
        Map incoming PWM (e.g., 2 channels for bicopter) to rotor RPM and control surfaces.
        You can refine this mapping once you know which SITL motors -> which actuators.
        """
        # Typical 1000–2000us -> 0–max_rpm
        max_rpm = 8000.0

        def pwm_to_rpm(p):
            return max(0.0, min(max_rpm, (p - 1000.0) / 1000.0 * max_rpm))

        # Assume pwm[0], pwm[1] are two motors
        rpm0 = pwm_to_rpm(pwm[0])
        rpm1 = pwm_to_rpm(pwm[1])
        omega0 = rpm0 * 2.0 * math.pi / 60.0
        omega1 = rpm1 * 2.0 * math.pi / 60.0

        self.Omega_list = np.array([omega0, omega1])

        # Example: use other channels for control surfaces if you have them
        # For now, keep zero deflections
        self.deltas = torch.zeros(4, device=self.device, dtype=self.dtype)

    def step(self, dt=None):
        """
        One physics step:
        - reads state from PyBullet
        - calls aero
        - applies forces/torques
        - steps PyBullet
        - returns IMU-like data and pose, similar to physics_step() in robot.py [1][2]
        """
        if dt is None:
            dt = self.dt
        p.setTimeStep(dt)

        # Read state [2]
        pos, orn = p.getBasePositionAndOrientation(self.body)
        lin_vel_w, ang_vel_w = p.getBaseVelocity(self.body)

        mat = p.getMatrixFromQuaternion(orn)
        R_b2w = torch.tensor(mat, device=self.device, dtype=self.dtype).view(3, 3)
        R_w2b = R_b2w.t()

        V_body = R_w2b @ torch.tensor(lin_vel_w, device=self.device, dtype=self.dtype)
        pqr_body = R_w2b @ torch.tensor(ang_vel_w, device=self.device, dtype=self.dtype)

        # Aero [2]
        F_aero, M_aero = self.vehicle.compute_aero_loads(
            V_body, pqr_body, self.Omega_list, self.deltas, self.V_wind_body
        )
        F = F_aero.detach().cpu().numpy().tolist()
        M = M_aero.detach().cpu().numpy().tolist()

        p.applyExternalForce(self.body, -1, forceObj=F, posObj=[0, 0, 0], flags=p.LINK_FRAME)
        p.applyExternalTorque(self.body, -1, torqueObj=M, flags=p.LINK_FRAME)

        p.stepSimulation()
        self.time_now += dt

        # Kinematics / IMU estimate (similar in spirit to robot.py) [1]
        # Convert quaternion to Euler
        euler = p.getEulerFromQuaternion(orn)
        roll, pitch, yaw = euler

        # Compute accel in body frame by finite difference of body velocity
        velocity_body = V_body
        if self.last_velocity_body is None:
            self.last_velocity_body = velocity_body.clone()
        accel_body = (velocity_body - self.last_velocity_body) * (1.0 / dt)
        self.last_velocity_body = velocity_body.clone()

        # Remove gravity (gravity in world is -Z) and rotate to body frame
        g_world = torch.tensor([0.0, 0.0, -self.sim_cfg.gravity], device=self.device, dtype=self.dtype)
        g_body = R_w2b @ g_world
        accel_body = accel_body - g_body

        gyro_body = pqr_body

        # Prepare outputs as tuples/lists
        gyro = tuple(gyro_body.cpu().numpy().tolist())
        accel = tuple(accel_body.cpu().numpy().tolist())
        position = tuple(pos)
        attitude = (roll, pitch, yaw)
        velocity = tuple(V_body.cpu().numpy().tolist())

        return self.time_now, gyro, accel, position, attitude, velocity