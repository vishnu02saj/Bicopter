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
        self.last_results = []

    def compute_rotor_loads(self, V_body, pqr_body, Omega_list):

        total_F = torch.zeros(3, device=self.device)
        total_M = torch.zeros(3, device=self.device)

        v_inflow_list = []
        self.last_results = []
        for i in range(len(self.rotors)):

            omega = Omega_list[i]
            # Vehicle velocity at the rotor hub, expressed in its local frame.
            # BEMT uses local X as in-plane freestream and local Z as axial flow.
            V_hub_body = V_body + torch.linalg.cross(pqr_body, self.positions[i])
            V_hub_local = self.orientations[i].T @ V_hub_body

            res = self.rotors[i].solve(
                Omega=omega,
                rotation=self.rotations[i],
                Vinf=V_hub_local[0],
                Vc=V_hub_local[2],
            )
            self.last_results.append(res)

            # rotor-frame force
            F_local = torch.tensor(
                [0.0, 0.0, res['Fz']],
                dtype=torch.float32,
                device=self.device
            )

            # rotor-frame moment
            M_local = torch.tensor(
                [0.0, 0.0, res['Mz']],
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

            v_inflow_local = torch.stack([
                torch.zeros((), device=self.device),
                torch.zeros((), device=self.device),
                torch.as_tensor(res["vi"], dtype=torch.float32, device=self.device),
            ])
            v_inflow_list.append(self.orientations[i] @ v_inflow_local)

        return total_F, total_M, v_inflow_list
