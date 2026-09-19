"""Construction of interchangeable rotor aerodynamic models."""

from aero.BEMT import RotorBEMT
from aero.read_airfoil import AirfoilData
from aero.read_geom import PropellerGeometry
from aero.simple_rotor import SimpleRotor


IN_TO_M = 0.0254
SUPPORTED_ROTOR_MODELS = {"simple", "bemt"}


def normalize_rotor_model(model_name: str) -> str:
    """Return a validated, normalized rotor model name."""
    model = str(model_name).strip().lower()
    if model not in SUPPORTED_ROTOR_MODELS:
        choices = ", ".join(sorted(SUPPORTED_ROTOR_MODELS))
        raise ValueError(f"Unknown rotor model '{model_name}'. Choose one of: {choices}.")
    return model


def build_rotor_solver(rotor_cfg, flow, model_name: str, device="cpu"):
    """Build either the calibrated simple model or the geometry-based BEMT model."""
    model = normalize_rotor_model(model_name)

    if model == "simple":
        return SimpleRotor(Kt=rotor_cfg.kt, Kq=rotor_cfg.kq, device=device)

    geometry = PropellerGeometry(
        f"aero/propeller/{rotor_cfg.geometry}",
        Nr=rotor_cfg.Nbet,
        device=device,
    )
    airfoil_1 = AirfoilData(f"aero/airfoils/{rotor_cfg.airfoil_1}", device=device)
    airfoil_2 = AirfoilData(f"aero/airfoils/{rotor_cfg.airfoil_2}", device=device)
    return RotorBEMT(
        geometry,
        airfoil_1,
        airfoil_2,
        rotor_cfg.r_cut * IN_TO_M,
        rotor_cfg.r_trans1 * IN_TO_M,
        rotor_cfg.r_trans2 * IN_TO_M,
        rotor_cfg.B,
        rotor_cfg.Npsi,
        rho=flow.density,
        device=device,
    )
