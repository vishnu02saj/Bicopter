import torch

class SimpleRotor:
    def __init__(self, Kt, Kq, *args, device="cpu", **kwargs):
        """
        Initializes the simple rotor model. 
        Accepts *args and **kwargs to safely ignore BEMT-specific inputs 
        (like rotor_geom, airfoils, etc.) if swapped directly in an existing pipeline.
        """
        self.device = device
        self.Kt = torch.as_tensor(Kt, dtype=torch.float32, device=device)
        self.Kq = torch.as_tensor(Kq, dtype=torch.float32, device=device)

    def solve(self, Omega, rotation=1, Vinf=0.0, Vc=0.0):
        
        rotation = torch.as_tensor(rotation, dtype=torch.float32, device=self.device)
        Omega = torch.as_tensor(Omega, dtype=torch.float32, device=self.device)
        
        # Simple models typically ignore freestream and climb velocities, 
        # relying purely on angular velocity squared.
        Omega_sq = Omega**2
        
        # Thrust is proportional to Omega^2
        Fz = self.Kt * Omega_sq
        
        # Torque opposes the direction of rotation
        Mz = -rotation * self.Kq * Omega_sq
        
        # Planar forces, rolling/pitching moments, and induced velocity 
        # are zeroed out in a basic lumped-parameter model.
        zero_tensor = torch.zeros_like(Fz)
        
        return {
            "vi": zero_tensor,
            "Fx": zero_tensor,
            "Fy": zero_tensor,
            "Fz": Fz,
            "Mx": zero_tensor,
            "My": zero_tensor,
            "Mz": Mz
        }