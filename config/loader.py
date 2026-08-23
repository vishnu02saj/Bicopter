import yaml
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

    return vehicle, flow, rotors, wings, fuselages, sim
