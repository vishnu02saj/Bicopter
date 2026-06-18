import argparse
import time
import numpy as np
import pybullet as p
import pybullet_data

from vehicle import QuadBiplane
from pathlib import Path
from config.loader import load_yaml


# =============================
# CLI
# =============================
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


# =============================
# Simulation
# =============================
def main():
    args = parse_args()
    # ---------- resolve config
    if args.config is None:
        default_cfg = Path(__file__).parent / "config" / "quad_biplane.yaml"
        params = load_yaml(default_cfg)
    else:
        params = load_yaml(args.config)

    # ---------- load params
    params = load_yaml(args.config)

    # ---------- physics
    if getattr(params.sim, "gui", True):
        p.connect(p.GUI)
    else:
        p.connect(p.DIRECT)

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -params.sim.gravity)
    p.setTimeStep(params.sim.dt)

    # ---------- world
    p.loadURDF("plane.urdf")
    body = p.loadURDF("cube.urdf", [0, 0, 1], globalScaling=0.5)

    # ---------- vehicle
    vehicle = QuadBiplane(params)
    vehicle.attach_body(body)

    hover = np.sqrt(
        params.vehicle.mass * params.sim.gravity /
        (4 * params.rotor.kf)
    )

    sim_time = getattr(params.sim, "duration", None)
    t = 0.0

    while sim_time is None or t < sim_time:
        vehicle.step(np.array([hover] * 4))
        p.stepSimulation()

        if getattr(params.sim, "gui", True):
            time.sleep(params.sim.dt)

        t += params.sim.dt

    print("Simulation finished")

# =============================
if __name__ == "__main__":
    main()