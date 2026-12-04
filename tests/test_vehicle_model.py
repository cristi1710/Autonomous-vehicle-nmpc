import unittest
import numpy as np
from models.vehicle_model import rk4_step_numpy

class TestVehicleModel(unittest.TestCase):
    def test_constant_speed(self):
        x0 = np.array([0.0, 0.0, 0.0, 10.0])
        x1 = rk4_step_numpy(x0, np.array([0.0, 0.0]), dt=0.1)
        np.testing.assert_allclose(x1, np.array([1.0, 0.0, 0.0, 10.0]), atol=1e-10)

    def test_constant_acceleration(self):
        x0 = np.array([0.0, 0.0, 0.0, 10.0])
        x1 = rk4_step_numpy(x0, np.array([2.0, 0.0]), dt=0.1)
        np.testing.assert_allclose(x1, np.array([1.01, 0.0, 0.0, 10.2]), atol=1e-10)

if __name__ == "__main__":
    unittest.main()
