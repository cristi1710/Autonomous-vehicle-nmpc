from dataclasses import replace
import json
from pathlib import Path

from analysis.metrics import compute_metrics
from analysis.provenance import save_environment
from config import NMPC
from control.nmpc import NMPCController
from scenarios.urban_scenario import INITIAL_STATE, WAYPOINTS, OBSTACLES
from simulation.simulator import simulate_nmpc

def run_case(horizon):
    cfg = replace(NMPC, horizon=horizon)
    controller = NMPCController(OBSTACLES, cfg=cfg, warm_start=True)
    result = simulate_nmpc(
        controller,
        INITIAL_STATE,
        WAYPOINTS,
        cfg=cfg,
    )
    metrics = compute_metrics(
        result,
        WAYPOINTS,
        OBSTACLES,
        cfg=cfg,
    )
    return metrics

def main():
    output = {}
    for horizon in (10, 20, 40):
        print(f"Running N={horizon}...")
        output[str(horizon)] = run_case(horizon)

    out_path = Path("outputs/benchmark_horizon.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Horizon benchmark ===")
    for horizon, metrics in output.items():
        print(
            f"N={horizon}: final={metrics['final_distance_m']:.3f} m, "
            f"mean={metrics['mean_solve_time_ms']:.2f} ms, "
            f"p95={metrics['p95_solve_time_ms']:.2f} ms, "
            f"deadline={100*metrics['deadline_compliance']:.1f}%"
        )

    save_environment()
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
