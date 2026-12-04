import os
import unittest

from analysis.metrics import compute_metrics
from config import NMPC
from control.nmpc import NMPCController
from scenarios.urban_scenario import INITIAL_STATE, WAYPOINTS, OBSTACLES
from simulation.simulator import simulate_nmpc

@unittest.skipUnless(os.getenv("RUN_NMPC_INTEGRATION_TESTS") == "1",
                     "Run explicitly with RUN_NMPC_INTEGRATION_TESTS=1")
class TestNmpcIntegration(unittest.TestCase):
    def test_reference_scenario_reaches_goal_and_respects_sampled_constraints(self):
        ctl = NMPCController(OBSTACLES)
        result = simulate_nmpc(ctl, INITIAL_STATE, WAYPOINTS)
        metrics = compute_metrics(result, WAYPOINTS, OBSTACLES)
        self.assertTrue(metrics["completed"], metrics["termination_reason"])
        self.assertEqual(metrics["solver_failure_count"], 0)
        # IPOPT tolerances and floating-point roundoff can produce tiny negatives.
        self.assertGreater(metrics["min_obstacle_constraint_margin_m"], -1e-5)
        self.assertGreater(metrics["min_road_constraint_margin_m"], -1e-5)
        self.assertLessEqual(metrics["final_distance_m"], NMPC.final_position_tolerance)
        self.assertLessEqual(metrics["final_speed_mps"], NMPC.final_speed_tolerance)
