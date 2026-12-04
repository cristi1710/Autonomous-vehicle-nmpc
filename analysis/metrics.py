import json
from pathlib import Path
import numpy as np

from config import VEHICLE, NMPC
from models.vehicle_model import body_center_numpy, body_corners_numpy

def compute_metrics(result, waypoints, obstacles, vehicle=VEHICLE, cfg=NMPC):
    states = result["states"]
    controls = result["controls"]
    solve_times = result["solve_times"]
    attempt_success_flags = result.get("attempt_solver_success", result["solver_success"])
    attempt_solve_times = result.get("attempt_solve_times", solve_times)

    # The last failed solve is counted even when its fallback was not applied.
    failed_attempts = ~np.asarray(attempt_success_flags, dtype=bool)
    failed_applied_steps = ~np.asarray(result["solver_success"], dtype=bool)
    solver_failure_count = int(np.count_nonzero(failed_attempts))
    fallback_applied_count = int(np.count_nonzero(failed_applied_steps))

    final_distance = float(np.linalg.norm(states[-1, :2] - waypoints[-1]))

    min_obstacle_margin = np.inf
    for state in states:
        center = body_center_numpy(state, vehicle)
        for obs in obstacles:
            distance = np.linalg.norm(center - np.array([obs.x, obs.y]))
            required = vehicle.collision_radius + obs.radius + vehicle.safety_margin
            min_obstacle_margin = min(min_obstacle_margin, distance - required)

    min_road_margin = np.inf
    for state in states:
        corners = body_corners_numpy(state, vehicle)
        low_margin = np.min(corners[:, 1] - cfg.road_y_min)
        high_margin = np.min(cfg.road_y_max - corners[:, 1])
        min_road_margin = min(min_road_margin, low_margin, high_margin)

    metrics = {
        "completed": bool(result.get("completed", False)),
        "termination_reason": result.get("termination_reason", "unknown"),
        "final_distance_m": final_distance,
        "final_speed_mps": float(states[-1, 3]),
        "min_obstacle_constraint_margin_m": (
            float(min_obstacle_margin) if np.isfinite(min_obstacle_margin) else None
        ),
        "min_road_margin_m": float(min_road_margin),
        "min_road_constraint_margin_m": float(min_road_margin - cfg.road_safety_buffer),
        "applied_control_steps": int(len(controls)),
        "solver_attempt_count": int(len(attempt_success_flags)),
        "solver_failure_count": solver_failure_count,
        "fallback_applied_count": fallback_applied_count,
        "solver_success_rate": (
            float(np.mean(attempt_success_flags)) if len(attempt_success_flags) else None
        ),
        "mean_solve_time_ms": (
            float(1000 * np.mean(attempt_solve_times)) if len(attempt_solve_times) else None
        ),
        "max_solve_time_ms": (
            float(1000 * np.max(attempt_solve_times)) if len(attempt_solve_times) else None
        ),
        "deadline_compliance": (
            float(np.mean(attempt_solve_times < cfg.dt)) if len(attempt_solve_times) else None
        ),
        "p95_solve_time_ms": (
            float(1000 * np.percentile(attempt_solve_times, 95)) if len(attempt_solve_times) else None
        ),
        "mean_solve_time_after_first_ms": (
            float(1000 * np.mean(attempt_solve_times[1:])) if len(attempt_solve_times) > 1 else None
        ),
        "deadline_compliance_after_first": (
            float(np.mean(attempt_solve_times[1:] < cfg.dt)) if len(attempt_solve_times) > 1 else None
        ),
    }

    if len(controls):
        metrics["max_abs_acceleration_mps2"] = float(np.max(np.abs(controls[:, 0])))
        metrics["max_abs_steering_deg"] = float(np.max(np.abs(np.rad2deg(controls[:, 1]))))
        if len(controls) > 1:
            accel_rate = np.diff(controls[:, 0]) / cfg.dt
            steer_rate = np.diff(controls[:, 1]) / cfg.dt
            metrics["max_abs_accel_rate_mps3"] = float(np.max(np.abs(accel_rate)))
            metrics["max_abs_steer_rate_degps"] = float(np.max(np.abs(np.rad2deg(steer_rate))))

    return metrics

def save_metrics(metrics, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
