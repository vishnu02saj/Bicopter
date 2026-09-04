#!/usr/bin/env python3
import os

# Force OpenGL 3.3 and GLSL 1.50 override BEFORE importing pybullet
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["MESA_GLSL_VERSION_OVERRIDE"] = "150"

import math
import numpy as np
import torch
import pybullet as p
import pybullet_data

from pymavlink.quaternion import Quaternion
from pymavlink.rotmat import Vector3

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


# ================================================================
# FRAME CONVERSION
# ================================================================

def vector_to_ap(vec):
    """
    Convert a PyBullet vector into ArduPilot/NED convention.

    PyBullet:
        X = forward
        Y = left/right according to the world
        Z = UP

    ArduPilot JSON:
        X = North
        Y = East
        Z = Down

    Conversion used by ArduPilot's own PyBullet JSON example:

        [x, y, z] -> [x, -y, -z]
    """

    return Vector3(
        float(vec[0]),
        float(-vec[1]),
        float(-vec[2])
    )


def vector3_to_tuple(v):
    """Convert pymavlink Vector3 to a normal Python tuple."""
    return (
        float(v.x),
        float(v.y),
        float(v.z)
    )


def quaternion_to_ap(q):
    """
    Convert PyBullet quaternion to ArduPilot quaternion.

    PyBullet:
        [x, y, z, w]

    ArduPilot Quaternion:
        [w, x, y, z]

    with the Y/Z frame conversion used by ArduPilot's
    official PyBullet JSON example.
    """

    return Quaternion([
        float(q[3]),
        float(q[0]),
        float(-q[1]),
        float(-q[2])
    ])


# ================================================================
# ROTATION MATRIX
# ================================================================

def get_rotation_matrix(euler_deg, device, dtype=torch.float32):
    """
    Convert Euler angles in degrees to a 3x3 PyBullet rotation matrix.
    """

    euler_rad = [
        np.radians(a)
        for a in euler_deg
    ]

    quat = p.getQuaternionFromEuler(euler_rad)

    mat = p.getMatrixFromQuaternion(quat)

    return torch.tensor(
        mat,
        device=device,
        dtype=dtype
    ).view(3, 3)


# ================================================================
# BUILD AERODYNAMIC MANAGERS
# ================================================================

def build_managers(
    rotors_cfg,
    wings_cfg,
    fuselages,
    flow,
    cg,
    device,
    dtype
):

    IN_TO_M = 0.0254

    # ============================================================
    # ROTORS
    # ============================================================

    instantiated_rotors = []
    r_positions = []
    r_orientations = []
    r_rotations = []

    for r_cfg in rotors_cfg:

        geom = PropellerGeometry(
            f"aero/propeller/{r_cfg.geometry}",
            Nr=r_cfg.Nbet,
            device=device
        )

        af1 = AirfoilData(
            f"aero/airfoils/{r_cfg.airfoil_1}",
            device=device
        )

        af2 = AirfoilData(
            f"aero/airfoils/{r_cfg.airfoil_2}",
            device=device
        )

        # --------------------------------------------------------
        # Simple rotor for testing
        # --------------------------------------------------------

        solver = SimpleRotor(
            Kt=0.00002624594,
            Kq=0.0,
            device=device
        )

        # --------------------------------------------------------
        # BEMT alternative
        # --------------------------------------------------------
        #
        # solver = RotorBEMT(
        #     geom,
        #     af1,
        #     af2,
        #     r_cfg.r_cut * IN_TO_M,
        #     r_cfg.r_trans1 * IN_TO_M,
        #     r_cfg.r_trans2 * IN_TO_M,
        #     r_cfg.B,
        #     r_cfg.Npsi,
        #     rho=flow.density,
        #     device=device,
        # )
        # --------------------------------------------------------

        instantiated_rotors.append(solver)

        # Position relative to CG
        pos = (
            torch.tensor(
                r_cfg.position,
                device=device,
                dtype=dtype
            ) - cg
        ) * IN_TO_M

        r_positions.append(pos)

        # Rotor orientation
        r_orientations.append(
            get_rotation_matrix(
                r_cfg.orientation,
                device=device,
                dtype=dtype
            )
        )

        # Rotor rotation direction
        r_rotations.append(
            torch.tensor(
                r_cfg.rotation,
                device=device,
                dtype=dtype
            )
        )

    rotor_manager = RotorLoads(
        rotors=instantiated_rotors,
        positions=r_positions,
        orientations=r_orientations,
        rotations=r_rotations,
        device=device,
    )

    # ============================================================
    # WINGS
    # ============================================================

    instantiated_wings = []
    w_positions = []
    w_orientations = []
    w_params = []

    for w_cfg in wings_cfg:

        af = AirfoilData(
            f"aero/airfoils/{w_cfg.airfoil}",
            device=device
        )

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

        w_positions.append(
            (
                torch.tensor(
                    w_cfg.position,
                    device=device,
                    dtype=dtype
                ) - cg
            ) * IN_TO_M
        )

        w_orientations.append(
            get_rotation_matrix(
                w_cfg.orientation,
                device=device,
                dtype=dtype
            )
        )

        w_params.append({
            "prop_y":
                abs(rotors_cfg[0].position[1]) * IN_TO_M,

            "prop_dia":
                rotors_cfg[0].diameter * IN_TO_M,
        })

    wing_manager = WingLoads(
        instantiated_wings,
        w_positions,
        w_orientations,
        w_params,
        device=device
    )

    # ============================================================
    # FUSELAGES
    # ============================================================

    instantiated_fuselages = []
    f_positions = []
    f_orientations = []

    for f_cfg in fuselages:

        fuse_model = FlatPlateFuselage(
            area=f_cfg.area * (IN_TO_M ** 2),
            length=f_cfg.length * IN_TO_M,
            rho=flow.density,
            device=device,
        )

        instantiated_fuselages.append(fuse_model)

        pos = (
            torch.tensor(
                f_cfg.position,
                device=device,
                dtype=dtype
            ) - cg
        ) * IN_TO_M

        f_positions.append(pos)

        f_orientations.append(
            get_rotation_matrix(
                f_cfg.orientation,
                device=device,
                dtype=dtype
            )
        )

    fuse_manager = FuselageLoads(
        instantiated_fuselages,
        f_positions,
        f_orientations,
        device=device
    )

    return (
        rotor_manager,
        wing_manager,
        fuse_manager
    )


# ================================================================
# BICOPTER SIMULATOR
# ================================================================

class BicopterSim:

    def __init__(self, config_path):

        self.config_path = config_path

        # ========================================================
        # CONFIGURATION
        # ========================================================

        (
            self.vehicle_cfg,
            self.flow,
            self.rotors_cfg,
            self.wings_cfg,
            self.fuselages,
            self.sim_cfg
        ) = load_structured_config(config_path)

        self.device = self.sim_cfg.device
        self.dtype = torch.float32

        self.cg = torch.tensor(
            self.vehicle_cfg.cg,
            device=self.device,
            dtype=self.dtype
        )

        # Physics resolution timestep
        self.dt = float(self.sim_cfg.dt)

        self.use_gui = self.sim_cfg.gui

        # ========================================================
        # AERODYNAMICS
        # ========================================================

        (
            rotor_manager,
            wing_manager,
            fuse_manager
        ) = build_managers(
            self.rotors_cfg,
            self.wings_cfg,
            self.fuselages,
            self.flow,
            self.cg,
            self.device,
            self.dtype
        )

        self.vehicle = VehicleDynamics(
            self.vehicle_cfg,
            rotor_manager,
            wing_manager,
            fuse_manager,
            device=self.device
        )

        # ========================================================
        # PYBULLET INITIALIZATION
        # ========================================================

        if self.use_gui:

            cid = p.connect(p.GUI)

            if cid < 0:
                print(
                    "GUI connection failed. "
                    "Falling back to DIRECT."
                )

                cid = p.connect(p.DIRECT)

        else:

            cid = p.connect(p.DIRECT)

        if cid < 0:
            raise RuntimeError(
                "PyBullet connection failed."
            )

        print(
            f"PyBullet connected with id={cid}"
        )

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )

        p.setGravity(
            0,
            0,
            -self.sim_cfg.gravity
        )

        p.setTimeStep(self.dt)

        p.setRealTimeSimulation(0)

        # ========================================================
        # GROUND
        # ========================================================

        try:

            p.loadURDF(
                "plane.urdf"
            )

        except Exception as e:

            print(
                "Warning: could not load plane.urdf:",
                e
            )

        # ========================================================
        # VEHICLE BODY
        # ========================================================

        I = self.vehicle_cfg.inertia

        Ixx = I[0]
        Iyy = I[4]
        Izz = I[8]

        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.4, 0.4, 0.05]
        )

        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.4, 0.4, 0.05],
            rgbaColor=[0.2, 0.4, 0.9, 1.0],
        )

        # ========================================================
        # INITIAL POSITION
        # ========================================================

        start_pos = [0.0, 0.0, 0.1]
        start_orn = [0.0, 0.0, 0.0, 1.0]

        self.body = p.createMultiBody(
            baseMass=self.vehicle_cfg.mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=start_pos,
            baseOrientation=start_orn,
        )

        p.changeDynamics(
            self.body,
            -1,
            localInertiaDiagonal=[
                Ixx,
                Iyy,
                Izz
            ]
        )

        # ========================================================
        # INTERNAL STATE
        # ========================================================

        self.time_now = 0.0

        # Previous velocity in ArduPilot NED earth frame.
        self.last_velocity_ap = None

        self.V_wind_body = torch.zeros(
            3,
            device=self.device,
            dtype=self.dtype
        )

        # Rotor angular velocities [rad/s]
        self.Omega_list = np.array(
            [0.0, 0.0],
            dtype=np.float64
        )

        # Control surface deflections
        self.deltas = torch.zeros(
            4,
            device=self.device,
            dtype=self.dtype
        )

    # ============================================================
    # RESET
    # ============================================================

    def reset(self):

        p.resetBasePositionAndOrientation(
            self.body,
            [0.0, 0.0,0.1],
            [0.0, 0.0, 0.0,1.0]
        )

        p.resetBaseVelocity(
            self.body,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        )

        self.time_now = 0.0

        self.last_velocity_ap = None

        self.Omega_list = np.array(
            [0.0, 0.0],
            dtype=np.float64
        )

        self.deltas.zero_()

    # ============================================================
    # PWM -> ROTOR SPEED
    # ============================================================

    def pwm_to_controls(self, pwm):
        def pwm_to_rpm(pwm_value, slope, intercept):
            rpm = float(pwm_value) * slope - intercept
            return max(0.0, rpm)

        # SITL motor 0 & 1 mapping
        rpm0 = pwm_to_rpm(pwm[1], 8.2494, 7894.8)
        rpm1 = pwm_to_rpm(pwm[0], 8.1751, 7795.2)

        omega0 = rpm0 * 2.0 * math.pi / 60.0
        omega1 = rpm1 * 2.0 * math.pi / 60.0

        self.Omega_list = np.array([omega0, omega1], dtype=np.float64)
        self.deltas.zero_()

    # ============================================================
    # PHYSICS STEP
    # ============================================================

    def step(self, dt=None):
        """
        Advance physics by 'dt' seconds (if provided) or fallback to 'self.dt'.
        Supports sub-stepping if the requested dt is larger than the physics timestep.
        """
        # Determine target step time requested by caller/SITL
        target_dt = float(dt) if (dt is not None and dt > 0) else self.dt

        # Calculate number of sub-steps needed to reach target_dt using self.dt resolution
        substeps = max(1, int(round(target_dt / self.dt)))
        actual_substep_dt = target_dt / substeps

        # Update PyBullet timestep if it changed
        p.setTimeStep(actual_substep_dt)

        # Run physics sub-steps
        for _ in range(substeps):
            # Read state before applying force
            pos_b, orn_b = p.getBasePositionAndOrientation(self.body)
            lin_v_b, ang_v_b = p.getBaseVelocity(self.body)

            # Compute and apply aero loads
            mat = p.getMatrixFromQuaternion(orn_b)
            R_w2b = torch.tensor(mat, device=self.device, dtype=self.dtype).view(3, 3).t()
            V_body = R_w2b @ torch.tensor(lin_v_b, device=self.device, dtype=self.dtype)
            pqr_body = R_w2b @ torch.tensor(ang_v_b, device=self.device, dtype=self.dtype)

            F_aero, M_aero = self.vehicle.compute_aero_loads(
                V_body, pqr_body, self.Omega_list, self.deltas, self.V_wind_body
            )

            p.applyExternalForce(
                self.body,
                -1,
                forceObj=F_aero.detach().cpu().numpy().tolist(),
                posObj=[0, 0, 0],
                flags=p.LINK_FRAME
            )
            p.applyExternalTorque(
                self.body,
                -1,
                torqueObj=M_aero.detach().cpu().numpy().tolist(),
                flags=p.LINK_FRAME
            )

            p.stepSimulation()

        self.time_now += target_dt

        # ========================================================
        # READ STATE AFTER PHYSICS STEP
        # ========================================================

        pos, orn = p.getBasePositionAndOrientation(self.body)
        lin_vel_w, ang_vel_w = p.getBaseVelocity(self.body)

        # ========================================================
        # PYBULLET QUATERNION -> ARDUPILOT QUATERNION
        # ========================================================

        q_ap = quaternion_to_ap(orn)

        # ========================================================
        # ATTITUDE (ArduPilot Euler angles, radians)
        # ========================================================

        roll, pitch, yaw = q_ap.euler

        # ========================================================
        # POSITION & VELOCITY (PyBullet [X,Y,Z] -> ArduPilot [N,E,D])
        # ========================================================

        position_ap = vector_to_ap(pos)
        velocity_ap = vector_to_ap(lin_vel_w)

        # ========================================================
        # ANGULAR VELOCITY
        # ========================================================

        omega_ap_earth = vector_to_ap(ang_vel_w)
        dcm = q_ap.dcm
        gyro_ap = dcm.transposed() * omega_ap_earth

        # ========================================================
        # ACCELERATION
        # ========================================================

        if self.last_velocity_ap is None:
            accel_ap_earth = Vector3(0.0, 0.0, 0.0)
        else:
            accel_ap_earth = (velocity_ap - self.last_velocity_ap) * (1.0 / target_dt)

        self.last_velocity_ap = velocity_ap

        # ========================================================
        # GRAVITY / SPECIFIC FORCE
        # ========================================================

        accel_ap_earth.z -= self.sim_cfg.gravity

        # ========================================================
        # EARTH NED ACCELERATION -> BODY FRAME
        # ========================================================

        accel_ap_body = dcm.transposed() * accel_ap_earth

        # ========================================================
        # CONVERT TO JSON-FRIENDLY TUPLES
        # ========================================================

        gyro = vector3_to_tuple(gyro_ap)
        accel = vector3_to_tuple(accel_ap_body)
        position = vector3_to_tuple(position_ap)
        velocity = vector3_to_tuple(velocity_ap)

        # attitude = (
        #     float(math.degrees(roll)),
        #     float(math.degrees(pitch)),
        #     float(math.degrees(yaw))
        # )
        attitude = (
                    float(roll),
                    float(pitch),
                    float(yaw)
                )
        

        return (
            self.time_now,
            gyro,
            accel,
            position,
            attitude,
            velocity
        )