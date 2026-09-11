import torch

class FlatPlateFuselage:
    def __init__(self, area, length, rho=1.225, device="cpu"):
        self.S = area 
        self.L = length 
        self.rho = rho
        self.device = device

    def compute_loads(self, V_local):
        
        u, v, w = V_local[0], V_local[1], V_local[2]
        
        vinf = torch.norm(V_local)
        q = 0.5 * self.rho * vinf**2
        alpha = torch.atan2(w, -u + 1e-6)
        beta = torch.atan2(v, -u + 1e-6)

        cl = 2.5 * torch.sin(alpha) * torch.cos(alpha)
        cd0 = 0.2
        cd = cd0 + 2.0 * torch.sin(alpha)**2 + 2.0 * torch.sin(beta)**2
        cy_coeff = -0.3 * torch.sign(torch.sin(beta))#2.0 * torch.sin(beta) 

        
        dLift = q * self.S * cl
        dDrag = q * self.S * cd
        
        Fx = torch.tensor(0.0, device=self.device)#dLift * torch.sin(alpha) - dDrag * torch.cos(alpha)
        Fy = q * self.S * cy_coeff 
        Fz = torch.tensor(0.0, device=self.device)#dLift * torch.cos(alpha) + dDrag * torch.sin(alpha)
        
        My = torch.tensor(0.0, device=self.device)
        Mz = torch.tensor(0.0, device=self.device)
        Mx = torch.tensor(0.0, device=self.device)

        return {
            'F_local': torch.stack([Fx, Fy, Fz]),
            'M_local': torch.stack([Mx, My, Mz])
        }

class FuselageLoads:
    def __init__(self, items, positions, orientations, device="cpu"):
        self.items = items
        self.positions = positions
        self.orientations = orientations
        self.device = device

    def compute_total_loads(self, V_body, pqr_body):
        total_F = torch.zeros(3, device=self.device)
        total_M = torch.zeros(3, device=self.device)

        for i, fuse in enumerate(self.items):
            V_induced_by_rot = torch.linalg.cross(pqr_body, self.positions[i])
            V_body_at_fuse = V_body - V_induced_by_rot

            V_local = torch.matmul(self.orientations[i].T, V_body_at_fuse)
            res = fuse.compute_loads(V_local)

            F_body = torch.matmul(self.orientations[i], res['F_local'])
            
            M_aero_body = torch.matmul(self.orientations[i], res['M_local']) 
            M_arm_body = torch.linalg.cross(self.positions[i], F_body)

            total_F += F_body
            total_M += (M_arm_body + M_aero_body)
        return total_F, total_M