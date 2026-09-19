import yaml
import torch
from dataclasses import dataclass
from typing import List

@dataclass
class Vehicle:
    mass: float
    inertia: List[float]
    cg: List[float]

@dataclass
class FlowConditions:    
    density: float
    viscosity: float

@dataclass
class Rotor:
    id: int
    rotation: int
    position: List[float]
    orientation: List[float]
    r_cut: float
    r_trans1: float
    r_trans2: float
    diameter: float
    Nbet: int
    Npsi: int
    B: int
    geometry: str
    airfoil_1: str
    airfoil_2: str

@dataclass
class Wing:
    id: int
    position: List[float]
    orientation: List[float]
    span: float
    chord: float
    N: int
    aileron_span: float
    airfoil: str

@dataclass
class Fuslage:
    id: int
    position: List[float]
    orientation: List[float]
    area: float
    length: float   

@dataclass
class Sim:
    device: str
    dt: float
    duration: float
    gravity: float
    gui: bool
    


def resolve_torch_device(requested_device: str) -> torch.device:
    """Resolve the configured compute device and fail clearly when unavailable.

    ``cpu``, ``cuda`` (or ``cuda:N``), and ``auto`` are accepted in the YAML.
    ``auto`` prefers CUDA when it is available and otherwise uses CPU.
    """
    requested = str(requested_device).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Configured device '{requested_device}', but CUDA is not available. "
            "Set sim.device to 'cpu' or 'auto', or install a CUDA-enabled PyTorch build."
        )
    return device


def load_structured_config(file_path):

    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)

    vehicle = Vehicle(**data['vehicle'])
    flow = FlowConditions(**data['flowconditions'])

    rotors = [Rotor(**r) for r in data.get('rotors', [])]

    wings_data = data.get('wings')
    wings = [] if not wings_data else [Wing(**w) for w in wings_data]

    fuselages_data = data.get('fuselages')
    fuselages = [] if not fuselages_data else [Fuslage(**f) for f in fuselages_data]

    sim = Sim(**data['sim'])
    sim.device = resolve_torch_device(sim.device)

    return vehicle, flow, rotors, wings, fuselages, sim
