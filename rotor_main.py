import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from pathlib import Path
from config.loader import load_structured_config

from aero.read_geom import PropellerGeometry
from aero.read_airfoil import AirfoilData
from aero.BEMT import RotorBEMT

def parse_args():
    parser = argparse.ArgumentParser(
        description="Quadrotor Biplane Simulator"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to aircraft YAML (e.g. config/quad_biplane.yaml)"
    )

    return parser.parse_args()

_, flow, rotors, _, _ = load_structured_config("config/quad_biplane.yaml")

geometry = rotors[0].geometry
r_cut = rotors[0].r_cut * 0.0254
r_trans1 = rotors[0].r_trans1 * 0.0254
r_trans2 = rotors[0].r_trans2 * 0.0254
airfoil_1 = rotors[0].airfoil_1
airfoil_2 = rotors[0].airfoil_2
Nbet = rotors[0].Nbet
Npsi = rotors[0].Npsi
B = rotors[0].B

geom = PropellerGeometry("aero/propeller/"+geometry, Nr=Nbet)
airfoil_1 = AirfoilData("aero/airfoils/"+airfoil_1)
airfoil_2 = AirfoilData("aero/airfoils/"+airfoil_2)

rho = flow.density

solver = RotorBEMT(geom, airfoil_1, airfoil_2, r_cut, r_trans1, r_trans2, B, Npsi)

Vinf = 0.0
Vc = 0.0
rotation=rotors[0].rotation


omega_range = np.linspace(10, 500, 60)

T_list = []
Q_list = []

for Omega in omega_range:

    result = solver.solve(Omega, rotation, Vinf, Vc)

    T_list.append(result["Fz"])
    Q_list.append(result["Mz"])

rpm = omega_range * 60 / (2*np.pi)

df = pd.read_csv(
            "aero/propeller/12x8E_perf.dat",
            sep=r"\s+",
            names=["1", "2", "3", "4", "5","6", "7", "8", "9", "Q","T", "22", "21", "32", "12","rpm"],
            skiprows=0,
            header=None
        )


plt.figure()

plt.plot(rpm, T_list, label='BEMT')
plt.scatter(df["rpm"], df["T"], label='APC', color = 'orange')
plt.xlabel("RPM")
plt.ylabel("Thrust (N)")
plt.title("Propeller Thrust Curve")
plt.legend()
plt.grid(True)

plt.figure()

plt.plot(rpm, Q_list, label='BEMT')
plt.scatter(df["rpm"], df["Q"], label='APC', color ='orange' )
plt.xlabel("RPM")
plt.ylabel("Torque (N·m)")
plt.title("Propeller Torque Curve")
plt.legend()
plt.grid(True)

plt.show()