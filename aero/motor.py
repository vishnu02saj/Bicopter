import torch

class MotorDynamics:
    def __init__(self, tau=0.04, max_accel=1500.0, initial_Omega=0.0, device="cpu"):
        """
        tau: Time constant of the motor/ESC response in seconds (e.g., 0.03 - 0.08 s for quadcopters).
        max_accel: Maximum physical angular acceleration limit in rad/s^2 (slew rate limit).
        initial_Omega: Initial motor speed in rad/s.
        """
        self.device = device
        self.tau = torch.as_tensor(tau, dtype=torch.float32, device=device)
        self.max_accel = torch.as_tensor(max_accel, dtype=torch.float32, device=device)
        self.Omega = torch.as_tensor(initial_Omega, dtype=torch.float32, device=device)
        self.last_target_accel = torch.zeros((), dtype=torch.float32, device=device)
        self.last_applied_accel = torch.zeros((), dtype=torch.float32, device=device)
        self.last_slew_limited = False

    def reset(self, initial_Omega=0.0):
        """Resets rotor speed state."""
        self.Omega = torch.as_tensor(initial_Omega, dtype=torch.float32, device=self.device)
        self.last_target_accel.zero_()
        self.last_applied_accel.zero_()
        self.last_slew_limited = False

    def step(self, Omega_cmd, dt):
        """
        Advances the motor speed by time step dt given a commanded Omega_cmd (rad/s).
        Returns actual realized angular speed (rad/s).
        """
        Omega_cmd = torch.as_tensor(Omega_cmd, dtype=torch.float32, device=self.device)
        dt = torch.as_tensor(dt, dtype=torch.float32, device=self.device)

        # Unconstrained first-order rate request: dOmega/dt = (Omega_cmd - Omega) / tau
        dOmega_target = (Omega_cmd - self.Omega) / self.tau

        # Clamp acceleration to realistic physical saturation limits
        dOmega_clamped = torch.clamp(dOmega_target, min=-self.max_accel, max=self.max_accel)
        self.last_target_accel.copy_(dOmega_target)
        self.last_applied_accel.copy_(dOmega_clamped)
        self.last_slew_limited = bool(torch.abs(dOmega_target) > self.max_accel)

        # Euler step update
        self.Omega = torch.clamp(self.Omega + dOmega_clamped * dt, min=0.0)
        return self.Omega
