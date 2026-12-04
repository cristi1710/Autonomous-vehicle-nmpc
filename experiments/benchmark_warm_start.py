import json
from pathlib import Path

from analysis.metrics import compute_metrics
from analysis.provenance import save_environment
from config import NMPC
from control.nmpc import NMPCController
from scenarios.urban_scenario import INITIAL_STATE, WAYPOINTS, OBSTACLES
from simulation.simulator import simulate_nmpc

def run_case(warm_start):
    controller = NMPCController(
        OBSTACLES,
        cfg=NMPC,
        warm_start=warm_start,
    )
    result = simulate_nmpc(
        controller,
        INITIAL_STATE,
        WAYPOINTS,
        cfg=NMPC,
    )
    return compute_metrics(
        result,
        WAYPOINTS,
        OBSTACLES,
        cfg=NMPC,
    )

def main():
    output = {}

    for name, enabled in (("cold_start", False), ("warm_start", True)):
        print(f"Running {name}...")
        output[name] = run_case(enabled)

    out_path = Path("outputs/benchmark_warm_start.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n Warm-start benchmark")
    for name, metrics in output.items():
        print(
            f"{name}: mean={metrics['mean_solve_time_after_first_ms']:.2f} ms, "
            f"p95={metrics['p95_solve_time_ms']:.2f} ms, "
            f"deadline={100*metrics['deadline_compliance_after_first']:.1f}%"
        )

    save_environment()
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
