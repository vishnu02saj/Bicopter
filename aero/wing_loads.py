import torch

class WingLoads:
    def __init__(self, wings, positions, orientations, wing_params, device="cpu"):
        self.wings = wings
        self.positions = positions
        self.orientations = orientations
        self.params = wing_params
        self.device = device

    def compute_wing_loads(self, V_body, pqr_body, v_inflow_list, deltas):
        total_F = torch.zeros(3, device=self.device)
        total_M = torch.zeros(3, device=self.device)

        for i, wing in enumerate(self.wings):
            V_induced_by_rot = torch.linalg.cross(pqr_body, self.positions[i])
            V_body_at_wing = V_body
            V_body_at_wing[1] = V_body_at_wing[1] - V_induced_by_rot[1] 
            V_wing_local = torch.matmul(self.orientations[i].T, V_body_at_wing)
            pqr_local = torch.matmul(self.orientations[i].T, pqr_body)
            
            v_l_local = torch.matmul(self.orientations[i].T, v_inflow_list[i*2])
            v_r_local = torch.matmul(self.orientations[i].T, v_inflow_list[i*2+1])  
            delta = [deltas[i*2], deltas[i*2+1]]

            p = self.params[i]
            Gamma, cl, cd, cm, w_ind = wing.solve(
                V_wing=V_wing_local,
                v_left=v_l_local,
                v_right=v_r_local,
                prop_y=p['prop_y'],
                prop_diameter=p['prop_dia'],
                omega=pqr_local,
                delta=delta
            )
            
            res = wing.compute_forces_and_moments(
                V_wing_local, v_l_local, v_r_local, 
                p['prop_y'], p['prop_dia'], pqr_local,
                Gamma, cl, cd, cm, w_ind
            )

            F_local = torch.stack([res['Fx'], res['Fy'], res['Fz']])
            M_local = torch.stack([res['Mx'], res['My'], res['Mz']])

            F_body = torch.matmul(self.orientations[i], F_local)
            #print('F:',F_local)
            #print('M:',M_local)
            M_aero_body = torch.matmul(self.orientations[i], M_local)
            M_arm_body = torch.linalg.cross(self.positions[i], F_body)

            total_F += F_body
            total_M += (M_aero_body + M_arm_body)

        return total_F, total_M