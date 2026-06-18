import numpy as np
import pybullet as p

from aero.rotor import RotorModel
from aero.wing import BiplaneWing

def quat_to_rot(q):
    """Quaternion → rotation matrix (body→world)."""
    return np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)

class QuadBiplane:
    def __init__(self, params):
        self.params = params
        self.mass = params.vehicle.mass
        self.rotor = RotorModel(params.rotor)
        self.wing = BiplaneWing(params.wing)
        self.body = None

    def attach_body(self, body_id):
        self.body = body_id

    def get_state(self):
        pos, quat = p.getBasePositionAndOrientation(self.body)
        vel, ang = p.getBaseVelocity(self.body)

        R = quat_to_rot(quat)
        
        vel_body = R.T @ np.array(vel)
        omega_body = R.T @ np.array(ang) 

        return np.array(pos), R, vel_body, omega_body

    def step(self, omega_cmd):
        pos, R, vel_body, omega_body = self.get_state()

        F_rot, tau_rot = self.rotor.forces_and_torques(omega_cmd)
        F_wing, tau_wing = self.wing.forces_and_torque(vel_body, omega_body)

        F_body = F_rot + F_wing
        tau_body = tau_rot + tau_wing

        p.applyExternalForce(self.body, -1, forceObj=F_body, posObj=[0,0,0], flags=p.LINK_FRAME)
        p.applyExternalTorque(self.body, -1, torqueObj=tau_body, flags=p.LINK_FRAME)