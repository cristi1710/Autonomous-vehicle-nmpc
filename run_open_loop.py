from pathlib import Path
import numpy as np

from config import NMPC, VEHICLE
from control.lookahead_manager import PolylineLookahead
from control.nmpc import NMPCController
from scenarios.urban_scenario import INITIAL_STATE, WAYPOINTS, OBSTACLES
from plotting.visualization import plot_trajectory_technical

def main():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    route = PolylineLookahead(
        WAYPOINTS,
        NMPC.lookahead_distance,
        NMPC.final_approach_distance,
        obstacles=OBSTACLES,
        obstacle_inflation=(VEHICLE.collision_radius + VEHICLE.safety_margin),
        target_search_step=NMPC.target_search_step,
    )
    info = route.update(INITIAL_STATE[:2])

    controller = NMPCController(OBSTACLES)
    result = controller.solve(
        state=INITIAL_STATE,
        target=info["target"],
        previous_control=np.zeros(2),
        final_mode=info["final_mode"],
    )

    if not result["success"]:
        print("Open-loop solve failed")
        print(result["message"])
        return

    print("Open-loop solve succeeded")
    print("Look-ahead target:", info["target"])
    print(f"Cost: {result['cost']:.6f}")
    print(f"Iterations: {result['iterations']}")
    print(f"Solve time: {1000*result['solve_time']:.2f} ms")
    print("First control [a, delta]:", result["u"])

    plot_trajectory_technical(
        result["X"].T, WAYPOINTS, OBSTACLES,
        output_dir / "open_loop.png",
        targets=np.asarray([info["target"]]),
        show=False,
    )

if __name__ == "__main__":
    main()
