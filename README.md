# Autonomous Vehicle NMPC

A Python project that uses **Nonlinear Model Predictive Control (NMPC)** to guide a simulated car along a route while avoiding static obstacles. The focus is on modeling, optimization and control, not on building a complete self-driving system.

![Vehicle trajectory](outputs/trajectory_presentation.png)

**Full technical document (Romanian):** [PROJECT_NMPC_COMPLETE.pdf](PROJECT_NMPC_COMPLETE.pdf). It includes the mathematical formulation, results, limitations and the main implementation choices.

## What the project does

At each simulation step, the controller:

1. Finds a target ahead on the waypoint route.
2. Predicts the car motion over the next 20 steps.
3. Solves a constrained optimization problem using CasADi and IPOPT.
4. Applies the first acceleration and steering command.
5. Repeats with the updated vehicle state.

The controller uses the previous solution as an initial guess (**warm-start**) to reduce solve time in typical runs.

## Model and constraints

The state is `x = [X, Y, psi, v]` (position, heading, speed), and the input is `u = [a, delta]` (acceleration, steering angle).

The kinematic bicycle model is:

```text
X_dot   = v * cos(psi)
Y_dot   = v * sin(psi)
psi_dot = v / L * tan(delta)
v_dot   = a
```

The simulation and the optimizer both use **RK4**, with a `0.1 s` time step. Optimization uses **multiple shooting** and a prediction horizon of `N = 20` (2 seconds).

The constraints include:

- Speed: `0 ... 15 m/s`.
- Acceleration: `-4 ... 2.5 m/s^2`.
- Steering: `-30 ... 30 degrees`.
- Limits on changes in acceleration and steering between steps.
- Static obstacle clearance using a conservative circular vehicle envelope.
- All four corners of the car inside the road, with an extra `0.25 m` buffer.

The car dimensions are based on the Skoda Octavia Combi 2024, with a `2.686 m` wheelbase. The initial state position refers to the rear axle, not the body center.

## Run the project

Install dependencies from the repository folder:

```bash
python -m pip install -r requirements.txt
```

Run the main closed-loop simulation:

```bash
python run_nmpc.py
```

Other useful commands:

```bash
python run_model_test.py                 # Check two simple RK4 cases
python run_open_loop.py                  # Solve one prediction problem (outputs/open_loop.png)
python -m unittest discover -s tests -v # Unit tests
```

For the longer integration test:

```bash
# Linux / WSL
RUN_NMPC_INTEGRATION_TESTS=1 python -m unittest discover -s tests -v
```

On Windows PowerShell, first set `$env:RUN_NMPC_INTEGRATION_TESTS="1"`, then run `python -m unittest discover -s tests -v`.

### Benchmarks

```bash
python -m experiments.benchmark_horizon
python -m experiments.benchmark_warm_start
```

These scripts compare `N = 10, 20, 40` and cold-start versus warm-start. They save their results in `outputs/`. You can compare JSON results using `python -m analysis.compare_metrics file1.json file2.json`.

## Main results

Reference closed-loop run, provided from **WSL2 on 3 December 2026** (see `outputs/metrics.json` and `outputs/environment.json`):

| Metric | Result |
| --- | ---: |
| Reached destination | Yes |
| Applied control steps | 113 |
| Final distance to goal | 1.083 m |
| Final speed | 0.397 m/s |
| Successful solver attempts | 113 / 113 |
| Mean solve time | 13.58 ms |
| P95 solve time | 26.61 ms |
| Maximum solve time | 297.57 ms |
| Under 100 ms control period | 99.12% |

The first solve takes longer than the control period. **These numbers do not establish hard real-time performance.** Timings vary with the machine and solver environment. Benchmark runs can also follow different trajectories: the cold-start run in the included comparison did not reach the goal, so its timing is not a controlled same-state speedup measurement.

The numerical obstacle constraint margin can be slightly negative (around `-1e-8 m`) because of solver tolerance. Road and obstacle constraints are checked at prediction nodes; safety between samples and after solver failure is not formally guaranteed.

When IPOPT fails, a limited fallback command is applied (gentle braking while moving). After five consecutive failures, the simulation stops. This is a **best-effort fallback**, not an independent safety controller.

## Project files

```text
config.py              Parameters, weights and limits
models/                Vehicle model and RK4
control/               Look-ahead logic and NMPC optimization
scenarios/             Waypoints and obstacles
simulation/            Closed-loop simulation
plotting/              Graphs
analysis/              Metrics and environment information
experiments/           Benchmarks
tests/                 Unit and integration tests
outputs/               Saved plots and reference JSON results
run_nmpc.py            Main entry point
run_open_loop.py       One-step optimization demo
run_model_test.py      Simple RK4 examples
```

`outputs/baseline_supplied/` keeps previous results for reference. Running simulations or benchmarks updates the corresponding files in `outputs/`.

## Limitations

This is a kinematic simulation with static obstacles and perfect state feedback. It does not model tire slip, disturbances, moving obstacles, hardware delays or guaranteed collision avoidance. A more complete system would need an independent safety mechanism and additional validation.
