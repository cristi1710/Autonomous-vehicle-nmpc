import math
import unittest
from unittest.mock import patch

import numpy as np

from config import NMPC, VEHICLE
from control.nmpc import NMPCController, rate_limited_fallback

class TestFallback(unittest.TestCase):
    def test_from_zero_control(self):
        u = rate_limited_fallback(np.array([0, 0, 0, 4.0]), [0, 0])
        np.testing.assert_allclose(u, [-NMPC.dt * VEHICLE.accel_rate_max, 0.0])

    def test_at_rest_does_not_command_reverse(self):
        u = rate_limited_fallback([0, 0, 0, 0], [0, 0])
        np.testing.assert_allclose(u, [0.0, 0.0])

    def test_limits_hold_for_extreme_previous_commands(self):
        for previous in ([VEHICLE.a_max, VEHICLE.steer_max],
                         [VEHICLE.a_min, -VEHICLE.steer_max],
                         [1.0, -0.3]):
            previous = np.asarray(previous)
            u = rate_limited_fallback([0, 0, 0, 7], previous)
            self.assertLessEqual(abs(u[0] - previous[0]), VEHICLE.accel_rate_max * NMPC.dt + 1e-12)
            self.assertLessEqual(abs(u[1] - previous[1]), VEHICLE.steer_rate_max * NMPC.dt + 1e-12)
            self.assertTrue(VEHICLE.a_min <= u[0] <= VEHICLE.a_max)
            self.assertTrue(-VEHICLE.steer_max <= u[1] <= VEHICLE.steer_max)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            rate_limited_fallback([0, 0], [0, 0])

    def test_controller_returns_limited_fallback_on_solver_failure(self):
        with patch("control.nmpc.NMPCProblem") as fake_problem:
            fake_problem.return_value.opti.solve.side_effect = RuntimeError("infeasible")
            ctl = NMPCController([])
            result = ctl.solve([0, 0, 0, 6], [10, 0], [2, 0.4])
        self.assertFalse(result["success"])
        self.assertIn("infeasible", result["message"])
        self.assertAlmostEqual(result["u"][0], 2 - VEHICLE.accel_rate_max * NMPC.dt)
        self.assertAlmostEqual(result["u"][1], 0.4 - VEHICLE.steer_rate_max * NMPC.dt)

if __name__ == "__main__":
    unittest.main()
