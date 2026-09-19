#!/usr/bin/env python3
import os

# Force Mesa CPU software rendering to eliminate VMware GPU glitches
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["MESA_GLSL_VERSION_OVERRIDE"] = "330"

import atexit
import csv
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
from aero.motor import MotorDynamics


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

    def __init__(self, config_path, log_filename=None):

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

        # Fixed integration resolution.  SITL frames may cover multiple of these
        # steps, but must never overwrite this configured value.
        self.physics_dt = float(self.sim_cfg.dt)
        if self.physics_dt <= 0.0:
            raise ValueError("sim.dt must be greater than zero")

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
        # MOTOR DYNAMICS INITIALIZATION
        # ========================================================

        # Individual Motor Dynamics for Rotor 0 and Rotor 1
        self.motors = [
            MotorDynamics(tau=0.16, max_accel=2000, device=self.device),
            MotorDynamics(tau=0.16, max_accel=2000, device=self.device)
        ]

        # Target commanded speeds [rad/s]
        self.Omega_cmd_list = np.array([0.0, 0.0], dtype=np.float64)

        # PWM values paired with Omega_cmd_list after SITL channel reordering.
        self.motor_pwm_list = np.array([0.0, 0.0], dtype=np.float64)

        # Realized/actual rotor angular velocities [rad/s]
        self.Omega_list = np.array([0.0, 0.0], dtype=np.float64)

        # Metadata for aligning each physics sample with the SITL actuator
        # packet and the ROS controller log through wall time.
        self.sitl_frame_number = -1
        self.sitl_frame_rate_hz = 0
        self.sitl_wall_timestamp = 0.0
        self.sitl_wall_timestamp_ns = 0
        self.sitl_pwm_outputs = np.zeros(16, dtype=np.float64)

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

        p.setTimeStep(self.physics_dt)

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
        # VEHICLE BODY (LOAD URDF & OVERRIDE DYNAMICS)
        # ========================================================

        start_pos = [0.0, 0.0, 0.1]
        start_orn = [0.0, 0.0, 0.0, 1.0]

        # Load URDF file
        self.body = p.loadURDF(
            "config/bicopter.urdf",
            basePosition=start_pos,
            baseOrientation=start_orn,
            useFixedBase=False
        )

        # Override mass and inertia from vehicle_cfg
        I = self.vehicle_cfg.inertia
        Ixx = float(I[0])
        Iyy = float(I[4])
        Izz = float(I[8])

        p.changeDynamics(
            self.body,
            -1,  # -1 targets the base link
            mass=float(self.vehicle_cfg.mass),
            localInertiaDiagonal=[Ixx, Iyy, Izz]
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

        # Control surface deflections
        self.deltas = torch.zeros(
            4,
            device=self.device,
            dtype=self.dtype
        )

        # ========================================================
        # DATA LOGGER INITIALIZATION
        # ========================================================

        self.log_filename = log_filename
        self.log_file = None
        self.csv_writer = None
        self._physics_rows_since_flush = 0

        # High-rate Bullet logging is optional: the bridge already writes the
        # lower-rate SITL telemetry stream.  Avoid disk and CPU overhead unless
        # a physics log was explicitly requested.
        if self.log_filename is not None:
            self.log_file = open(self.log_filename, mode="w", newline="")
            self.csv_writer = csv.writer(self.log_file)

        # omega_0 and omega_1 are realized rotor angular speeds in rad/s.
            self.csv_writer.writerow([
            "time",
            "wall_timestamp", "wall_timestamp_ns",
            "sitl_frame", "sitl_frame_rate_hz",
            "substep_index", "substep_count", "substep_dt_s",
            "pos_x", "pos_y", "pos_z",
            "orn_x", "orn_y", "orn_z", "orn_w",
            "lin_vel_x", "lin_vel_y", "lin_vel_z",
            "ang_vel_x", "ang_vel_y", "ang_vel_z",
            "F_aero_x", "F_aero_y", "F_aero_z",
            "M_aero_x", "M_aero_y", "M_aero_z",
            *[f"sitl_pwm_{index}" for index in range(16)],
            "pwm_0", "pwm_1",
            "omega_cmd_0", "omega_cmd_1",
            "omega_0", "omega_1",
            "omega_error_0", "omega_error_1",
            "omega_target_accel_0", "omega_target_accel_1",
            "omega_applied_accel_0", "omega_applied_accel_1",
            "slew_limited_0", "slew_limited_1",
            "rotor_thrust_0", "rotor_thrust_1",
            ])
            self.log_file.flush()

        # Register exit hook to ensure log file is properly closed on Ctrl+C
        atexit.register(self.close_log)

    def close_log(self):
        """Flushes and closes the CSV log file gracefully."""
        if self.log_file is not None and not self.log_file.closed:
            self.log_file.flush()
            self.log_file.close()
            print(f"\n[BicopterSim] Data log successfully saved to: {self.log_filename}")

    # ============================================================
    # RESET
    # ============================================================

    def reset(self):

        p.resetBasePositionAndOrientation(
            self.body,
            [0.0, 0.0, 0.1],
            [0.0, 0.0, 0.0, 1.0]
        )

        p.resetBaseVelocity(
            self.body,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        )

        self.time_now = 0.0

        self.last_velocity_ap = None

        # Reset motor internal dynamic states
        for motor in self.motors:
            motor.reset(initial_Omega=0.0)

        self.Omega_cmd_list = np.array([0.0, 0.0], dtype=np.float64)
        self.Omega_list = np.array([0.0, 0.0], dtype=np.float64)
        self.motor_pwm_list = np.array([0.0, 0.0], dtype=np.float64)
        self.sitl_frame_number = -1
        self.sitl_frame_rate_hz = 0
        self.sitl_wall_timestamp = 0.0
        self.sitl_wall_timestamp_ns = 0
        self.sitl_pwm_outputs.fill(0.0)

        self.deltas.zero_()

    def _enforce_planar_constraint(self):
        """Project the vehicle onto its mechanical Y-Z/roll motion space.

        The physical test article is mechanically constrained to translation in
        Y/Z and rotation about body X.  Projecting the Bullet state every
        substep matches that mechanism and Isaac's explicit planar constraint;
        very large out-of-plane inertias alone still permit numerical drift.
        """
        pos, orn = p.getBasePositionAndOrientation(self.body)
        lin_vel, ang_vel = p.getBaseVelocity(self.body)
        roll = p.getEulerFromQuaternion(orn)[0]

        constrained_pos = [0.0, pos[1], pos[2]]
        constrained_orn = p.getQuaternionFromEuler([roll, 0.0, 0.0])
        constrained_lin_vel = [0.0, lin_vel[1], lin_vel[2]]
        constrained_ang_vel = [ang_vel[0], 0.0, 0.0]

        p.resetBasePositionAndOrientation(
            self.body,
            constrained_pos,
            constrained_orn,
        )
        p.resetBaseVelocity(
            self.body,
            constrained_lin_vel,
            constrained_ang_vel,
        )
        return constrained_pos, constrained_orn, constrained_lin_vel, constrained_ang_vel

    # ============================================================
    # PWM -> ROTOR SPEED
    # ============================================================

    def pwm_to_controls(
        self,
        pwm,
        frame_number=None,
        frame_rate_hz=None,
        wall_timestamp=None,
        wall_timestamp_ns=None,
    ):
        def pwm_to_rpm(pwm_value, slope, intercept):
            rpm = float(pwm_value) * slope - intercept
            return max(0.0, rpm)

        raw_pwm = np.asarray(pwm, dtype=np.float64).reshape(-1)
        self.sitl_pwm_outputs.fill(0.0)
        copied_outputs = min(len(raw_pwm), len(self.sitl_pwm_outputs))
        self.sitl_pwm_outputs[:copied_outputs] = raw_pwm[:copied_outputs]
        if frame_number is not None:
            self.sitl_frame_number = int(frame_number)
        if frame_rate_hz is not None:
            self.sitl_frame_rate_hz = int(frame_rate_hz)
        if wall_timestamp is not None:
            self.sitl_wall_timestamp = float(wall_timestamp)
        if wall_timestamp_ns is not None:
            self.sitl_wall_timestamp_ns = int(wall_timestamp_ns)

        # Use the symmetric calibration from the Isaac training configuration.
        # Keep the SITL channel reordering: pwm[1] drives rotor 0 and pwm[0]
        # drives rotor 1.
        rpm0_cmd = pwm_to_rpm(raw_pwm[1], 8.2494, 7894.79)
        rpm1_cmd = pwm_to_rpm(raw_pwm[0], 8.2494, 7894.79)

        omega0_cmd = rpm0_cmd * 2.0 * math.pi / 60.0
        omega1_cmd = rpm1_cmd * 2.0 * math.pi / 60.0

        # Store commanded speeds; motor dynamics will step toward these
        self.Omega_cmd_list = np.array([omega0_cmd, omega1_cmd], dtype=np.float64)
        self.motor_pwm_list = np.array([raw_pwm[1], raw_pwm[0]], dtype=np.float64)
        self.deltas.zero_()

    # ============================================================
    # PHYSICS STEP
    # ============================================================

    def step(self, dt=None):
        """
        Advance physics by 'dt' seconds (if provided) or by ``physics_dt``.
        Supports sub-stepping if the requested dt is larger than the physics timestep.
        """
        # Determine target step time requested by caller/SITL
        target_dt = float(dt) if (dt is not None and dt > 0) else self.physics_dt

        # Never integrate with a step larger than the configured physics
        # resolution.  A faster SITL frame is still represented exactly with a
        # smaller final step instead of delaying the controller.
        substeps = max(1, int(math.ceil(target_dt / self.physics_dt)))
        actual_substep_dt = target_dt / substeps

        # Update PyBullet timestep if it changed
        p.setTimeStep(actual_substep_dt)

        # Run physics sub-steps
        for substep_index in range(substeps):
            # Match the vehicle's mechanical constraint and Isaac's projection
            # before calculating body-frame loads.
            self._enforce_planar_constraint()

            # Advance motor dynamics to update realized physical rotor speeds
            omega0_actual = self.motors[0].step(self.Omega_cmd_list[0], actual_substep_dt).item()
            omega1_actual = self.motors[1].step(self.Omega_cmd_list[1], actual_substep_dt).item()
            self.Omega_list = np.array([omega0_actual, omega1_actual], dtype=np.float64)
            omega_error = self.Omega_cmd_list - self.Omega_list
            target_accel = np.array(
                [motor.last_target_accel.item() for motor in self.motors],
                dtype=np.float64,
            )
            applied_accel = np.array(
                [motor.last_applied_accel.item() for motor in self.motors],
                dtype=np.float64,
            )
            slew_limited = [int(motor.last_slew_limited) for motor in self.motors]

            # Read state before applying force
            pos_b, orn_b = p.getBasePositionAndOrientation(self.body)
            lin_v_b, ang_v_b = p.getBaseVelocity(self.body)

            # Compute and apply aero loads using true/realized rotor speeds
            mat = p.getMatrixFromQuaternion(orn_b)
            R_w2b = torch.tensor(mat, device=self.device, dtype=self.dtype).view(3, 3).t()
            V_body = R_w2b @ torch.tensor(lin_v_b, device=self.device, dtype=self.dtype)
            pqr_body = R_w2b @ torch.tensor(ang_v_b, device=self.device, dtype=self.dtype)

            with torch.no_grad():
                F_aero, M_aero = self.vehicle.compute_aero_loads(
                    V_body, pqr_body, self.Omega_list, self.deltas, self.V_wind_body
                )

            f_list = F_aero.cpu().numpy().tolist()
            m_list = M_aero.cpu().numpy().tolist()
            rotor_thrust = [
                float(self.vehicle.rotor_manager.rotors[index].Kt.item())
                * self.Omega_list[index] ** 2
                for index in range(2)
            ]

            p.applyExternalForce(
                self.body,
                -1,
                forceObj=f_list,
                posObj=[0, 0, 0],
                flags=p.LINK_FRAME
            )
            p.applyExternalTorque(
                self.body,
                -1,
                torqueObj=m_list,
                flags=p.LINK_FRAME
            )
            # ====================================================
            # DATA LOGGING ENTRY (commanded and realized speeds are rad/s)
            # ====================================================
            if self.csv_writer is not None:
                self.csv_writer.writerow([
                self.time_now,
                self.sitl_wall_timestamp, self.sitl_wall_timestamp_ns,
                self.sitl_frame_number, self.sitl_frame_rate_hz,
                substep_index, substeps, actual_substep_dt,
                pos_b[0], pos_b[1], pos_b[2],
                orn_b[0], orn_b[1], orn_b[2], orn_b[3],
                lin_v_b[0], lin_v_b[1], lin_v_b[2],
                ang_v_b[0], ang_v_b[1], ang_v_b[2],
                f_list[0], f_list[1], f_list[2],
                m_list[0], m_list[1], m_list[2],
                *self.sitl_pwm_outputs.tolist(),
                self.motor_pwm_list[0], self.motor_pwm_list[1],
                self.Omega_cmd_list[0], self.Omega_cmd_list[1],
                self.Omega_list[0], self.Omega_list[1],
                omega_error[0], omega_error[1],
                target_accel[0], target_accel[1],
                applied_accel[0], applied_accel[1],
                slew_limited[0], slew_limited[1],
                rotor_thrust[0], rotor_thrust[1],
                ])
                self._physics_rows_since_flush += 1
                if self._physics_rows_since_flush >= 100:
                    self.log_file.flush()
                    self._physics_rows_since_flush = 0

            p.stepSimulation()
            # Project once more so the state returned to ArduPilot never
            # contains a one-substep out-of-plane excursion.
            self._enforce_planar_constraint()
            self.time_now += actual_substep_dt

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
        quaternion = (
            float(q_ap[0]),  # w
            float(q_ap[1]),  # x
            float(q_ap[2]),  # y
            float(q_ap[3])   # z
        )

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
            velocity,
            quaternion
        )
