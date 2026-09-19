Activate the project environment:

source ~/modelling/bin/activate

Run the ArduPilot SITL bridge:

python run.py --config config/bicopter.yaml

`sim.dt` is the maximum physics integration step in seconds.  The bridge uses
the SITL frame rate as the requested elapsed simulation time and subdivides it
as needed, without changing `sim.dt`.

Choose the PyTorch device in `config/bicopter.yaml`:

- `cpu` for CPU execution.
- `cuda` or `cuda:0` for a CUDA GPU (raises a clear error if unavailable).
- `auto` to use CUDA when available, otherwise CPU.

High-rate PyBullet logging is disabled by default. Enable it only when needed:

python run.py --config config/bicopter.yaml --physics-log pybullet_sim_log.csv
