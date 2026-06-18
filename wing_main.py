from aero.read_airfoil import AirfoilData
from aero.LLT import WingLLT

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from pathlib import Path
from config.loader import load_structured_config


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

device = "cpu"

_, flow, _, wings, _ = load_structured_config("config/quad_biplane.yaml")

span = wings[0].span * 0.0254
chord = wings[0].chord * 0.0254
N = wings[0].N
aileron_span = wings[0].aileron_span * 0.0254

rho = 1.225
Vinf = 20.0

airfoil_file = wings[0].airfoil

alpha_sweep = np.linspace(-18, 18, 50) 

airfoil = AirfoilData("aero/airfoils/"+airfoil_file, device=device)

wing = WingLLT(
    span=span,
    chord=chord,
    N=N,
    aileron_span=aileron_span,
    rho=rho,
    airfoil=airfoil,
    device=device
)

CL = []
CD = []

for alpha_deg in alpha_sweep:

    alpha = np.deg2rad(alpha_deg)

    V = torch.zeros(3, N+1, device=device)

    V[0,:] = -Vinf*np.cos(alpha)
    V[2,:] = Vinf*np.sin(alpha)

    Gamma, cl, cd, cm, w = wing.solve(V, delta = 0.0)

    out = wing.compute_forces_and_moments(V, Gamma, cl, cd, cm, w)

    CL.append(out["CL"].item())
    CD.append(out["CD"].item())


df = pd.read_csv("aero/propeller/wing_data.dat", sep=r"\s+", skiprows=0)

plt.figure(figsize=(8, 5))
plt.plot(alpha_sweep, CL, label='LLT')
plt.scatter(df["AOA"], df["CL"], color='orange', label='Experimental Data', zorder=3)
plt.xlabel("Angle of Attack (deg)")
plt.ylabel("Lift Coefficient (CL)")
plt.title("3D Wing Lift Polar")
plt.legend()
plt.grid(True)

plt.figure(figsize=(8, 5))
plt.plot(alpha_sweep, CD, label='LLT')
plt.scatter(df["AOA"], df["CD"], color='orange', label='Experimental Data', zorder=3)
plt.xlabel("Angle of Attack (deg)")
plt.ylabel("Drag Coefficient (CD)")
plt.title("3D Wing Drag Polar")
plt.legend()
plt.grid(True)

plt.show()
