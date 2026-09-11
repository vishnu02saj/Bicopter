import torch

class VehicleDynamics:
    def __init__(self, vehicle_params, rotor_manager, wing_manager, fuse_manager, device="cpu"):
        self.params = vehicle_params
        self.rotor_manager = rotor_manager
        self.wing_manager = wing_manager
        self.fuse_manager = fuse_manager
        self.device = device
        self.dtype = torch.float32
        
        self.mass = vehicle_params.mass
        
        # We store inertia for reference, but PyBullet will handle the actual dynamics
        self.inertia_flat = torch.tensor(vehicle_params.inertia, device=device, dtype=self.dtype)

    def compute_aero_loads(self, V_body, pqr_body, Omega_list, deltas, V_wind_body):
        # FIX: Aerodynamic solvers expect the velocity of the vehicle relative to the air
        V_air = V_body - V_wind_body 

        # 1. Rotors
        total_F_rot, total_M_rot, v_inflow_list = self.rotor_manager.compute_rotor_loads(
            V_air, pqr_body, Omega_list
        )

        # 2. Wings
        total_F_wing, total_M_wing = self.wing_manager.compute_wing_loads(
            V_air, pqr_body, v_inflow_list, deltas
        )
        
        # 3. Fuselage
        total_F_fuse, total_M_fuse = self.fuse_manager.compute_total_loads(V_air, pqr_body)

        # 4. Total Aerodynamics
        # Uncomment wing and fuse when you are ready to include them
        F_aero = total_F_rot  #+ total_F_fuse #+ total_F_wing 
        M_aero = total_M_rot  #+ total_M_fuse #+ total_M_wing

        # Note: We removed gravity calculations! PyBullet applies gravity automatically 
        # to the rigid body. If you have a specific CG offset (like your [0, -0.004, 0]), 
        # it is better to define that offset directly in PyBullet's URDF or multibody creation.

        return F_aero, M_aero