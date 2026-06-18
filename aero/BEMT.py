import torch


class RotorBEMT:

    def __init__(self, rotor_geom, airfoil_1, airfoil_2, r_cut, r_trans1, r_trans2,
                 B=2, Npsi=36, rho = 1.225, device="cpu"):

        self.geom = rotor_geom
        self.airfoil_1 = airfoil_1
        self.airfoil_2 = airfoil_2

        self.rho = rho
        self.device = device

        self.r = torch.as_tensor(rotor_geom.r, dtype=torch.float32, device=device)
        self.c = torch.as_tensor(rotor_geom.chord, dtype=torch.float32, device=device)
        self.twist = torch.as_tensor(rotor_geom.twist, dtype=torch.float32, device=device)

        self.B = B
        self.dr = torch.as_tensor(self.geom.dr, dtype=torch.float32, device=device)
        self.R = torch.as_tensor(rotor_geom.R, dtype=torch.float32, device=device)

        self.r_cut = r_cut
        self.r_trans1 = r_trans1
        self.r_trans2 = r_trans2

        self.Npsi = Npsi
        self.psi = torch.linspace(0, 2*torch.pi, Npsi + 1, device=device)[:-1]

    def airfoil_coefficients(self, alpha_deg):

        r = self.r

        cl1, cd1, cm1 = self.airfoil_1.get_coefficients(alpha_deg)
        cl2, cd2, cm2 = self.airfoil_2.get_coefficients(alpha_deg)

        mask1 = r < self.r_trans1
        mask2 = r > self.r_trans2
        mask_trans = (~mask1) & (~mask2)

        mask1 = mask1[:,None]
        mask2 = mask2[:,None]
        mask_trans = mask_trans[:,None]

        hub = (r < self.r_cut)[:,None]

        w = (r - self.r_trans1) / (self.r_trans2 - self.r_trans1)
        w = torch.clamp(w, 0.0, 1.0)
        w = 0.5*(1 - torch.cos(torch.pi*w))
        w = w[:,None]

        cl_blend = (1-w)*cl1 + w*cl2
        cd_blend = (1-w)*cd1 + w*cd2
        cm_blend = (1-w)*cm1 + w*cm2

        cl = torch.where(mask1, cl1,
            torch.where(mask2, cl2, cl_blend))

        cd = torch.where(mask1, cd1,
            torch.where(mask2, cd2, cd_blend))

        cm = torch.where(mask1, cm1,
            torch.where(mask2, cm2, cm_blend))

        cl = torch.where(hub, torch.zeros_like(cl), cl)
        cd = torch.where(hub, torch.zeros_like(cd), cd)
        cm = torch.where(hub, torch.zeros_like(cm), cm)
        return cl, cd, cm

    def prandtl(self, r, phi):
        
        B = self.B
        R = self.R
        f = (B/2) * (R-r) / (r*torch.abs(torch.sin(phi))+1e-10)
        F = (2/torch.pi) * torch.acos(torch.exp(-f))

        return torch.clamp(F,1e-3,1.0)

    def bemt_forces(self, rotation, vi, Omega, Vinf, Vc):

        r = self.r
        c = self.c
        dr = self.dr
        psi = self.psi

        rho = self.rho
        B = self.B

        r_grid, psi_grid = torch.meshgrid(r, psi, indexing="ij")

        Vt = Omega * r_grid + rotation * Vinf * torch.sin(psi_grid)
        Vz = (vi + Vc) * torch.ones_like(Vt)
        Vrel = torch.sqrt(Vt**2 + Vz**2)
        phi = torch.atan2(Vz, Vt)
        phi = torch.where(phi > torch.pi/2, phi - torch.pi, phi)
        phi = torch.where(phi < -torch.pi/2, phi + torch.pi, phi)


        alpha = self.twist[:,None] - phi
        alpha_deg = torch.rad2deg(alpha)
        cl, cd, cm = self.airfoil_coefficients(alpha_deg)
       
        F = self.prandtl(r_grid, phi)

        q = 0.5 * rho * Vrel**2
        dL = F * q * c[:,None] * cl * dr[:,None]
        dD = F * q * c[:,None] * cd * dr[:,None]
        dMac = F * q * c[:,None]**2 * cm * dr[:,None]

        dFa = dL*torch.cos(phi) - dD*torch.sin(phi)
        dFt = rotation * (dL*torch.sin(phi) + dD*torch.cos(phi))

        dFx = -dFt*torch.sin(psi_grid)
        dFy = dFt*torch.cos(psi_grid)
        dFz =  dFa

        Fx = B*torch.sum(dFx)/self.Npsi
        Fy = B*torch.sum(dFy)/self.Npsi
        Fz = B*torch.sum(dFz)/self.Npsi

        Mx = -torch.sum(r_grid*dFz*torch.sin(psi_grid))*B/self.Npsi
        My = torch.sum(r_grid*dFz*torch.cos(psi_grid))*B/self.Npsi

        Mz = (-torch.sum(r_grid*dFt)) * B / self.Npsi
        #Mz = (-torch.sum(r_grid*dFt) + torch.sum(dMac)) * B / self.Npsi

        return Fx, Fy, Fz, Mx, My, Mz

    def momentum_thrust(self, vi, Vinf, Vc):
        
        A = torch.pi * self.R**2
        Veff = torch.sqrt(Vinf**2 + (Vc + vi)**2)
        return 2 * self.rho * A * vi * Veff

    def residual(self, rotation, vi, Omega, Vinf, Vc):

        _,_,Fz,_,_,_ = self.bemt_forces(rotation, vi, Omega, Vinf, Vc)
        T_mom = self.momentum_thrust(vi, Vinf, Vc)
        return Fz - T_mom

    def solve_inflow(self, rotation, Omega, Vinf, Vc):

        #vi_low = -2*abs(Vinf) - 20
        #vi_high =  2*abs(Vinf) + 20
        v_tip = torch.abs(Omega * self.R)
        v_limit = 0.2 * v_tip + torch.abs(Vinf) + torch.abs(Vc) + 10.0
        vi_low = -v_limit
        vi_high = v_limit

        f_low = self.residual(rotation, vi_low, Omega, Vinf, Vc)
        f_high = self.residual(rotation, vi_high, Omega, Vinf, Vc)

        if f_low * f_high > 0:
            return 0.0
        
        for _ in range(60):
            vi_mid = 0.5 * (vi_low + vi_high)
            f_mid = self.residual(rotation, vi_mid, Omega, Vinf, Vc)
            if f_low * f_mid < 0:
                vi_high = vi_mid
                f_high = f_mid
            else:
                vi_low = vi_mid
                f_low = f_mid
        return vi_mid

    def solve(self, Omega, rotation=1, Vinf=0.0, Vc=0.0):

        rotation = torch.as_tensor(rotation, dtype=torch.float32, device=self.device)
        Omega = torch.as_tensor(Omega, dtype=torch.float32, device=self.device)
        Vinf  = torch.as_tensor(Vinf, dtype=torch.float32, device=self.device)
        Vc    = torch.as_tensor(Vc, dtype=torch.float32, device=self.device)
        vi = self.solve_inflow(rotation, Omega, Vinf, Vc)
        Fx,Fy,Fz,Mx,My,Mz = self.bemt_forces(rotation, vi, Omega, Vinf, Vc)
        P = Omega * Mz

        #print("Vi:", vi)
        return {
            "vi":vi,
            "Fx":Fx,
            "Fy":Fy,
            "Fz":Fz,
            "Mx":Mx,
            "My":My,
            "Mz":Mz
        }