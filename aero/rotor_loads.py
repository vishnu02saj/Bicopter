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

        for i in range(len(self.rotors)):
            V_induced_by_rot = torch.linalg.cross(pqr_body, self.positions[i])
            V_body_at_rotor = V_body - V_induced_by_rot
            V_local = torch.matmul(self.orientations[i].T, V_body_at_rotor)
            Vinf = torch.sqrt(V_local[0]**2 + V_local[1]**2)

            Vc = -V_local[2]
            
            psi = torch.atan2(-V_local[1], -V_local[0]) if Vinf > 1e-6 else torch.tensor(0.0)

            res = self.rotors[i].solve(Omega_list[i], self.rotations[i], Vinf, Vc)

            cos_p, sin_p = torch.cos(psi), torch.sin(psi)
            
            fx_wind = res['Fx']
            fy_wind = res['Fy']
            
            fx_local = cos_p * fx_wind - sin_p * fy_wind
            fy_local = sin_p * fx_wind + cos_p * fy_wind
            fz_local = res['Fz']

            mx_local = cos_p * res['Mx'] - sin_p * res['My']
            my_local = sin_p * res['Mx'] + cos_p * res['My']
            mz_local = res['Mz']

            F_local = torch.stack([fx_local, fy_local, fz_local])
            M_local = torch.stack([mx_local, my_local, mz_local])

            F_body = torch.matmul(self.orientations[i], F_local)
            M_rotor_body = torch.matmul(self.orientations[i], M_local)

            M_arm_body = torch.linalg.cross(self.positions[i], F_body)

            total_F += F_body
            total_M += (M_rotor_body + M_arm_body)

            v_ind_local = torch.tensor([0.0, 0.0, -res['vi']], device=self.device)
            v_inflow_list.append(torch.matmul(self.orientations[i], v_ind_local))

        return total_F, total_M, v_inflow_list