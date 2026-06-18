import torch
import numpy as np

class WingLLT:
    def __init__(self, span, chord, N, aileron_span, rho, airfoil, device="cpu"):
        self.device = device
        self.N = N
        self.b = span
        self.c = chord  
        self.rho = rho
        self.airfoil = airfoil
        self.aileron_span = aileron_span
        self.S = span * chord 
        self.AR = self.b**2 / self.S

        theta = torch.linspace(0, np.pi, N + 1, device=device)
        self.y = -(span / 2) * torch.cos(theta) 
        theta_ctrl = 0.5 * (theta[:-1] + theta[1:])
        self.y_ctrl = -(span / 2) * torch.cos(theta_ctrl)
        self.dy = self.y[1:] - self.y[:-1]
        
        Y_ctrl_mat = self.y_ctrl.unsqueeze(1)
        Y_left_node = self.y[:-1].unsqueeze(0)
        Y_right_node = self.y[1:].unsqueeze(0)
        
        self.AIC = (1.0 / (4.0 * np.pi)) * (1.0 / (Y_ctrl_mat - Y_left_node) - 1.0 / (Y_ctrl_mat - Y_right_node))


    def solve(self, V_wing, v_left, v_right, prop_y, prop_diameter, omega, delta=[0,0], max_iter=300, tolerance=1e-5):
  
        V_wing_base = torch.as_tensor(V_wing, device=self.device, dtype=torch.float32).view(3, 1)
        v_left_inflow = torch.as_tensor(v_left, device=self.device, dtype=torch.float32).view(3, 1)
        v_right_inflow = torch.as_tensor(v_right, device=self.device, dtype=torch.float32).view(3, 1)
        
        omega_tensor = torch.as_tensor(omega, device=self.device, dtype=torch.float32)
        p, q, r = omega_tensor[0], omega_tensor[1], omega_tensor[2]

        V_wing_ctrl = V_wing_base.repeat(1, self.N)

        V_rot = torch.zeros((3, self.N), device=self.device)
        V_rot[0, :] = r * self.y_ctrl   
        V_rot[2, :] = -p * self.y_ctrl  
        V_wing_ctrl += V_rot

        radius = prop_diameter / 2.0
        
        left_prop_mask = (self.y_ctrl >= prop_y - radius) & (self.y_ctrl <= prop_y + radius)
        right_prop_mask = (self.y_ctrl >= -prop_y - radius) & (self.y_ctrl <= -prop_y + radius)
        V_wing_ctrl[:, left_prop_mask] += v_left_inflow
        V_wing_ctrl[:, right_prop_mask] += v_right_inflow
      
        if isinstance(self.c, torch.Tensor) and self.c.numel() == self.N + 1:
            c_ctrl = 0.5 * (self.c[:-1] + self.c[1:])
        else:
            c_ctrl = self.c
        
        delta_array = torch.zeros(self.N, device=self.device)
       
        left_aileron_idx = self.y_ctrl > (self.b/2.0 - self.aileron_span)
        right_aileron_idx = self.y_ctrl < -(self.b/2.0 - self.aileron_span)

        delta_array[left_aileron_idx] = delta[0]     
        delta_array[right_aileron_idx] = delta[1]   
        tau = 0.47 

        vinf = torch.norm(V_wing_ctrl, dim=0)
        alpha_geo = torch.atan2(V_wing_ctrl[2], -V_wing_ctrl[0])
        
        alpha_geo_deg = torch.rad2deg(alpha_geo)
        cl_initial = self.airfoil.get_coefficients(alpha_geo_deg)[0]
        Gamma = 0.5 * vinf * c_ctrl * cl_initial
        
        relax = 0.05

        alpha_base = torch.atan2(V_wing_base[2, 0], -V_wing_base[0, 0])
        alpha_base_abs = torch.abs(torch.rad2deg(alpha_base))
        fade = torch.clamp((30.0 - alpha_base_abs) / 10.0, min=0.0, max=1.0)
        
        for k in range(max_iter):
            w = torch.matmul(self.AIC, Gamma)

            alpha_i = torch.atan2(w, vinf)
            alpha_i = alpha_i * fade

            alpha_eff = alpha_geo - alpha_i
            alpha_eff_deg = torch.rad2deg(alpha_eff)

            alpha_lookup = alpha_eff_deg + tau * delta_array

            cl, cd, cm = self.airfoil.get_coefficients(alpha_lookup)
            cl_corrected = cl / np.sqrt(1 + (2 / self.AR)**2)

            cd_penalty = 0.0002 * (torch.deg2rad(delta_array)**2) 
            #cm_penalty = -0.005 * delta_array  
            cm_penalty = 0  
            
            cd = cd + cd_penalty
            cm = cm + cm_penalty
            
            Gamma_new = 0.5 * vinf * c_ctrl * cl_corrected

            error = torch.max(torch.abs(Gamma_new - Gamma))
            Gamma = Gamma + relax * (Gamma_new - Gamma)

            if error < tolerance:
                break

        return Gamma, cl, cd, cm, w

    def compute_forces_and_moments(self, V_wing, v_left, v_right, prop_y, prop_diameter, omega, Gamma, cl, cd, cm, w):
        V_wing_base = torch.as_tensor(V_wing, device=self.device, dtype=torch.float32).view(3, 1)
        v_left_inflow = torch.as_tensor(v_left, device=self.device, dtype=torch.float32).view(3, 1)
        v_right_inflow = torch.as_tensor(v_right, device=self.device, dtype=torch.float32).view(3, 1)
        
        omega_tensor = torch.as_tensor(omega, device=self.device, dtype=torch.float32)
        p, q, r = omega_tensor[0], omega_tensor[1], omega_tensor[2]

        V_wing_ctrl = V_wing_base.repeat(1, self.N)

        V_rot = torch.zeros((3, self.N), device=self.device)
        V_rot[0, :] = r * self.y_ctrl   
        V_rot[2, :] = -p * self.y_ctrl  
        V_wing_ctrl += V_rot

        radius = prop_diameter / 2.0
        
        left_prop_mask = (self.y_ctrl >= prop_y - radius) & (self.y_ctrl <= prop_y + radius)
        right_prop_mask = (self.y_ctrl >= -prop_y - radius) & (self.y_ctrl <= -prop_y + radius)
        V_wing_ctrl[:, left_prop_mask] += v_left_inflow
        V_wing_ctrl[:, right_prop_mask] += v_right_inflow
        
        if isinstance(self.c, torch.Tensor) and self.c.numel() == self.N + 1:
            c_ctrl = 0.5 * (self.c[:-1] + self.c[1:])
        else:
            c_ctrl = self.c

        vinf = torch.norm(V_wing_ctrl, dim=0)
        q_dyn = 0.5 * self.rho * vinf**2
        
        alpha_geo = torch.atan2(V_wing_ctrl[2], -V_wing_ctrl[0])
        alpha_i = torch.atan2(w, vinf)
        
        dL = self.rho * vinf * Gamma * self.dy
        dDp = q_dyn * c_ctrl * cd * self.dy  
        
        dLift = dL * torch.cos(alpha_i) - dDp * torch.sin(alpha_i)
        dDrag = dL * torch.sin(alpha_i) + dDp * torch.cos(alpha_i)

        Total_Lift = torch.sum(dLift)
        Total_Drag = torch.sum(dDrag)

        dFx = dLift * torch.sin(alpha_geo) - dDrag * torch.cos(alpha_geo)
        dFy = torch.zeros_like(dLift)
        dFz = dLift * torch.cos(alpha_geo) + dDrag * torch.sin(alpha_geo)
        
        dMx = self.y_ctrl * dFz
        dMy = -q_dyn * (c_ctrl**2) * cm * self.dy
        dMz = -self.y_ctrl * dFx

        c_ref = self.S / self.b
        CL = Total_Lift / (torch.mean(q_dyn) * self.S)
        CD = Total_Drag / (torch.mean(q_dyn) * self.S)
        CS = torch.sum(dFy) / (torch.mean(q_dyn) * self.S) 
        
        CM = torch.sum(dMy) / (torch.mean(q_dyn) * self.S * c_ref)
        Cl = torch.sum(dMx) / (torch.mean(q_dyn) * self.S * self.b)
        Cn = torch.sum(dMz) / (torch.mean(q_dyn) * self.S * self.b)


        return {
            "Fx": torch.sum(dFx), "Fy": torch.sum(dFy), "Fz": torch.sum(dFz),
            "Mx": torch.sum(dMx), "My": torch.sum(dMy), "Mz": torch.sum(dMz),
        }