import torch
import pybullet as p
import numpy as np

class RotorLoads:
    def __init__(self, rotors, positions, orientations, rotations, device="cpu"):
        self.rotors = rotors
        self.positions = positions
        self.orientations = orientations
        self.rotations = rotations
        self.device = device

    def compute_rotor_loads(self, V_body, pqr_body, Omega_list):

        total_F = torch.zeros(3, device=self.device)
        total_M = torch.zeros(3, device=self.device)

        v_inflow_list = []
        KT = 0.098 * 1.225 * (0.3048**4) / ((2*np.pi)**2)
        KQ= 0.0
        for i in range(len(self.rotors)):

            omega = Omega_list[i]

            # thrust magnitude
            T = KT * omega**2

            # reaction torque
            Q = KQ * omega**2

            # rotor-frame force
            F_local = torch.tensor(
                [0.0, 0.0, T],
                dtype=torch.float32,
                device=self.device
            )

            # rotor-frame moment
            M_local = torch.tensor(
                [0.0, 0.0, self.rotations[i] * Q],
                dtype=torch.float32,
                device=self.device
            )

            # rotate into body frame
            F_body = self.orientations[i] @ F_local
            M_rotor_body = self.orientations[i] @ M_local

            # arm moment
            M_arm_body = torch.linalg.cross(self.positions[i], F_body)

            total_F += F_body
            total_M += M_rotor_body + M_arm_body

            # no induced velocity model
            v_inflow_list.append(torch.zeros(3, device=self.device))

        return total_F, total_M, v_inflow_list