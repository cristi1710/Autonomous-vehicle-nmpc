from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

from config import VEHICLE, NMPC
from models.vehicle_model import body_corners_numpy

def _add_vehicle_poses(ax, states, vehicle=VEHICLE, count=8):
    if len(states) <= 1:
        return
    pose_indices = np.unique(
        np.linspace(0, len(states) - 1, min(count, len(states))).astype(int)
    )
    for pose_index in pose_indices:
        ax.add_patch(
            Polygon(
                body_corners_numpy(states[pose_index], vehicle),
                closed=True,
                fill=False,
                linewidth=1.0,
            )
        )

def plot_trajectory_technical(
    states,
    waypoints,
    obstacles,
    output_path,
    cfg=NMPC,
    vehicle=VEHICLE,
    targets=None,
    show=False,
):
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.axhline(cfg.road_y_min, linestyle="--", linewidth=1.0, label="Road bounds")
    ax.axhline(cfg.road_y_max, linestyle="--", linewidth=1.0)
    ax.axhline(cfg.road_y_min + cfg.road_safety_buffer, linestyle=":", linewidth=1.0,
               label="Road safety buffer")
    ax.axhline(cfg.road_y_max - cfg.road_safety_buffer, linestyle=":", linewidth=1.0)

    ax.plot(waypoints[:, 0], waypoints[:, 1], "o--", label="Route waypoints")
    ax.plot(states[:, 0], states[:, 1], linewidth=2.0, label="Vehicle trajectory")

    for obs in obstacles:
        ax.add_patch(Circle((obs.x, obs.y), obs.radius, alpha=0.35))
        safety_radius = vehicle.collision_radius + obs.radius + vehicle.safety_margin
        ax.add_patch(
            Circle(
                (obs.x, obs.y),
                safety_radius,
                fill=False,
                linestyle="--",
                linewidth=1.0,
            )
        )

    if targets is not None and len(targets) > 0:
        target_sampling_step = max(1, len(targets) // 20)
        sampled_targets = targets[::target_sampling_step]
        ax.scatter(
            sampled_targets[:, 0],
            sampled_targets[:, 1],
            s=14,
            alpha=0.45,
            label="Look-ahead targets",
        )

    _add_vehicle_poses(ax, states, vehicle, count=8)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Autonomous Vehicle NMPC - Technical trajectory view")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_trajectory_presentation(
    states,
    waypoints,
    obstacles,
    output_path,
    cfg=NMPC,
    vehicle=VEHICLE,
    show=False,
):
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.axhline(cfg.road_y_min, linestyle="--", linewidth=1.0, label="Road boundary")
    ax.axhline(cfg.road_y_max, linestyle="--", linewidth=1.0)

    ax.plot(waypoints[:, 0], waypoints[:, 1], "o--", linewidth=1.0, label="Route")
    ax.plot(states[:, 0], states[:, 1], linewidth=2.3, label="NMPC trajectory")

    first_obstacle = True
    for obs in obstacles:
        ax.add_patch(
            Circle(
                (obs.x, obs.y),
                obs.radius,
                alpha=0.35,
                label="Static obstacle" if first_obstacle else None,
            )
        )
        first_obstacle = False

    for state in (states[0], states[-1]):
        ax.add_patch(
            Polygon(
                body_corners_numpy(state, vehicle),
                closed=True,
                fill=False,
                linewidth=1.2,
            )
        )

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Look-ahead NMPC with static obstacle avoidance")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)

    if show:
        plt.show()
    else:
        plt.close(fig)

def _plot_series(t, y, ylabel, title, output_path, show=False):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t, y)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)

def save_summary_plots(result, waypoints, obstacles, output_dir="outputs", show=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    states = result["states"]
    controls = result["controls"]
    attempt_solve_times = result.get("attempt_solve_times", result["solve_times"])
    targets = result["targets"]
    dt = result["dt"]

    plot_trajectory_technical(
        states,
        waypoints,
        obstacles,
        output_dir / "trajectory_technical.png",
        targets=targets,
        show=show,
    )
    plot_trajectory_presentation(
        states,
        waypoints,
        obstacles,
        output_dir / "trajectory_presentation.png",
        show=show,
    )

    state_times = np.arange(len(states)) * dt
    _plot_series(
        state_times,
        states[:, 3],
        "Speed [m/s]",
        "Vehicle speed",
        output_dir / "speed.png",
        show,
    )

    if len(controls):
        control_times = np.arange(len(controls)) * dt
        _plot_series(
            control_times,
            controls[:, 0],
            "Acceleration [m/s²]",
            "Applied acceleration",
            output_dir / "acceleration.png",
            show,
        )
        _plot_series(
            control_times,
            np.rad2deg(controls[:, 1]),
            "Steering [deg]",
            "Applied steering",
            output_dir / "steering.png",
            show,
        )

    if len(attempt_solve_times):
        # Attempt time includes the final failed solve, if a run stops there.
        solver_attempt_times = np.arange(len(attempt_solve_times)) * dt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(solver_attempt_times, 1000.0 * attempt_solve_times)
        ax.axhline(1000.0 * dt, linestyle="--", linewidth=1.0, label="Control deadline")
        ax.set_xlabel("Simulation time [s]")
        ax.set_ylabel("NLP solve time [ms]")
        ax.set_title("NMPC computational performance")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "solve_time.png", dpi=160)
        if show:
            plt.show()
        else:
            plt.close(fig)
