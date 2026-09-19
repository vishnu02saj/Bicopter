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

Choose the rotor aerodynamic model in the same `sim` section:

- `rotor_model: simple` uses the calibrated thrust/torque coefficients and is
  the default, fast model for SITL.
- `rotor_model: bemt` uses each rotor's geometry and airfoil polar files. It
  includes hub velocity and induced flow, but costs substantially more CPU/GPU
  time per physics step.

For `simple`, set `kt` and `kq` on each item in `rotors`; this supports a
different calibrated motor/propeller pair per rotor. Set shared motor/ESC
response parameters under `sim.motor`: `tau` in seconds and `max_accel` in
rad/s².

High-rate PyBullet logging is disabled by default. Enable it only when needed:

python run.py --config config/bicopter.yaml --physics-log pybullet_sim_log.csv
