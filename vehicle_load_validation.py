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
        
        inertia_flat = torch.tensor(vehicle_params.inertia, device=device, dtype=self.dtype)
        self.I = inertia_flat.view(3, 3)
        self.invI = torch.linalg.inv(self.I)

        self.gravity_mag = 9.81
        self.gravity_world = torch.tensor([0, 0, -self.gravity_mag], device=device, dtype=self.dtype)

    def compute_accelerations(self, V_body, pqr_body, Omega_list, deltas, R_world_to_body, V_wind_body):
        # Match the simulator convention: vehicle velocity relative to air.
        V_air = V_body - V_wind_body
        total_F_rot, total_M_rot, v_inflow_list = self.rotor_manager.compute_rotor_loads(
            V_air, pqr_body, Omega_list
        )

        total_F_wing, total_M_wing = self.wing_manager.compute_wing_loads(
            V_air, pqr_body, v_inflow_list, deltas
        )
        
        total_F_fuse, total_M_fuse = self.fuse_manager.compute_total_loads(V_air, pqr_body)

        F_aero = total_F_rot #+ total_F_wing + total_F_fuse
        M_aero = total_M_rot #+ total_M_wing + total_M_fuse

        F_gravity_body = torch.matmul(R_world_to_body, self.gravity_world * self.mass)
        pos = torch.tensor([0,-0.008,0])
        M_gravity_body = torch.linalg.cross(pos, F_gravity_body)
        F_extra = torch.tensor([0,0,0.0])

        F_total = F_aero + F_gravity_body + F_extra
        #F_total[1] = 0  
        #F_total = torch.tensor([0,0,0.0])
        M_total = M_aero + M_gravity_body
        #M_total = torch.tensor([0,0,0.0])

        accel_linear = (F_total / self.mass) - torch.linalg.cross(pqr_body, V_body)

        angular_momentum = torch.matmul(self.I, pqr_body)
        M_gyro = torch.linalg.cross(pqr_body, angular_momentum)
        
        accel_angular = torch.matmul(self.invI, (M_total - M_gyro))

        return accel_linear, accel_angular, F_total, M_aero
