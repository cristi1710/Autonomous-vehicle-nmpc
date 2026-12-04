import unittest
from types import SimpleNamespace

import numpy as np

from analysis.metrics import compute_metrics
from config import NMPC
from scenarios.urban_scenario import INITIAL_STATE, WAYPOINTS
from simulation.simulator import simulate_nmpc

class AlwaysFailController:
    def __init__(self):
        self.problem = SimpleNamespace(obstacles=[])
        self.resets = 0
        self.attempts = 0

    def solve(self, state, target, previous_control, **kwargs):
        self.attempts += 1
        return {"u": np.array([0.0, 0.0]), "success": False,
                "solve_time": 0.002, "iterations": np.nan, "cost": np.nan}

    def reset_warm_start(self):
        self.resets += 1

class TestFailureAccounting(unittest.TestCase):
    def test_fifth_solver_failure_is_counted_but_not_applied(self):
        ctl = AlwaysFailController()
        sim = simulate_nmpc(ctl, INITIAL_STATE, WAYPOINTS)
        self.assertEqual(sim["termination_reason"], "solver_failures")
        self.assertEqual(ctl.attempts, 5)
        self.assertEqual(ctl.resets, 5)
        self.assertEqual(len(sim["controls"]), 4)
        self.assertEqual(len(sim["states"]), 5)
        self.assertEqual(len(sim["attempt_solver_success"]), 5)
        metrics = compute_metrics(sim, WAYPOINTS, [])
        self.assertEqual(metrics["solver_attempt_count"], 5)
        self.assertEqual(metrics["solver_failure_count"], 5)
        self.assertEqual(metrics["fallback_applied_count"], 4)
        self.assertEqual(metrics["solver_success_rate"], 0.0)
        self.assertIsNone(metrics["min_obstacle_constraint_margin_m"])

if __name__ == "__main__":
    unittest.main()
