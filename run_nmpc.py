from pathlib import Path

from analysis.metrics import compute_metrics, save_metrics
from analysis.environment import save_environment
from control.nmpc import NMPCController
from plotting.visualization import save_summary_plots
from scenarios.urban_scenario import INITIAL_STATE, WAYPOINTS, OBSTACLES
from simulation.simulator import simulate_nmpc

def main():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    print("Building NMPC controller...")
    controller = NMPCController(OBSTACLES)

    print("Running closed-loop NMPC simulation...")
    result = simulate_nmpc(
        controller, INITIAL_STATE, WAYPOINTS
    )

    save_summary_plots(
        result, WAYPOINTS, OBSTACLES, output_dir, show=False
    )

    metrics = compute_metrics(result, WAYPOINTS, OBSTACLES)
    save_metrics(metrics, output_dir / "metrics.json")
    save_environment(output_dir / "environment.json")

    print("\nNMPC metrics")
    for metric_name in metrics:
        metric_value = metrics[metric_name]
        print(f"{metric_name}: {metric_value}")

    print("\nSaved plots, metrics.json and environment.json")

if __name__ == "__main__":
    main()
