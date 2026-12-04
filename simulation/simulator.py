import numpy as np

from config import VEHICLE, NMPC
from control.lookahead_manager import PolylineLookahead
from models.vehicle_model import rk4_step_numpy

def simulate_nmpc(controller, initial_state, waypoints, vehicle=VEHICLE, cfg=NMPC):
    state = np.asarray(initial_state, dtype=float).copy()
    previous_control = np.zeros(2)

    route = PolylineLookahead(
        waypoints,
        lookahead_distance=cfg.lookahead_distance,
        final_approach_distance=cfg.final_approach_distance,
        obstacles=controller.problem.obstacles,
        obstacle_inflation=(vehicle.collision_radius + vehicle.safety_margin),
        target_search_step=cfg.target_search_step,
    )

    states = [state.copy()]
    controls = []
    targets = []
    route_progress = []
    solve_times = []
    iterations = []
    costs = []
    solver_success = []
    # All solver attempts, including the final failed attempt that is not applied.
    attempt_solve_times = []
    attempt_solver_success = []
    consecutive_failures = 0
    termination_reason = "max_steps"
    completed = False
    stationary_counter = 0

    for step in range(cfg.max_sim_steps):
        route_info = route.update(state[:2])
        target = route_info["target"]
        final_mode = route_info["final_mode"]
        distance_before_solve = np.linalg.norm(state[:2] - waypoints[-1])
        capture_mode = final_mode and distance_before_solve <= cfg.capture_distance

        result = controller.solve(
            state=state,
            target=target,
            previous_control=previous_control,
            final_mode=final_mode,
            capture_mode=capture_mode,
        )

        control = result["u"]
        attempt_solve_times.append(result["solve_time"])
        attempt_solver_success.append(result["success"])

        if result["success"]:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            print(f"[warning] NLP failed at step {step}; fallback={control}")
            controller.reset_warm_start()
            if consecutive_failures >= 5:
                print("[warning] Five consecutive failures. Stopping.")
                termination_reason = "solver_failures"
                break

        state = rk4_step_numpy(state, control, cfg.dt, vehicle)
        state[3] = np.clip(state[3], vehicle.v_min, vehicle.v_max)

        states.append(state.copy())
        controls.append(control.copy())
        targets.append(target.copy())
        route_progress.append(route_info["progress_s"])
        solve_times.append(result["solve_time"])
        iterations.append(result["iterations"])
        costs.append(result["cost"])
        solver_success.append(result["success"])
        previous_control = control.copy()

        final_distance = np.linalg.norm(state[:2] - waypoints[-1])
        if (
            final_mode
            and final_distance <= cfg.final_position_tolerance
            and abs(state[3]) <= cfg.final_speed_tolerance
        ):
            print(
                f"Final destination reached at step {step + 1}: "
                f"distance={final_distance:.3f} m, speed={state[3]:.3f} m/s"
            )
            completed = True
            termination_reason = "goal_reached"
            break

        # Stop if the vehicle remains still outside the goal tolerance.
        if (
            final_mode
            and final_distance > cfg.final_position_tolerance
            and abs(state[3]) < cfg.stagnation_speed_threshold
            and np.linalg.norm(control) < cfg.stagnation_control_threshold
        ):
            stationary_counter += 1
        else:
            stationary_counter = 0

        if stationary_counter >= cfg.stagnation_window_steps:
            print(
                f"[warning] Terminal stagnation: distance={final_distance:.3f} m, "
                f"speed={state[3]:.3f} m/s"
            )
            termination_reason = "terminal_stagnation"
            break

    return {
        "states": np.asarray(states),
        "controls": np.asarray(controls),
        "targets": np.asarray(targets),
        "route_progress": np.asarray(route_progress),
        "solve_times": np.asarray(solve_times),
        "iterations": np.asarray(iterations),
        "costs": np.asarray(costs),
        "solver_success": np.asarray(solver_success),
        "attempt_solve_times": np.asarray(attempt_solve_times),
        "attempt_solver_success": np.asarray(attempt_solver_success),
        "completed": completed,
        "termination_reason": termination_reason,
        "dt": cfg.dt,
    }
