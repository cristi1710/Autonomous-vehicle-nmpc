import unittest
import numpy as np
from control.lookahead_manager import PolylineLookahead

class TestLookahead(unittest.TestCase):
    def test_straight_line_target(self):
        wp = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        manager = PolylineLookahead(wp, lookahead_distance=6.0, final_approach_distance=5.0)
        info = manager.update(np.array([0.0, 0.0]))
        np.testing.assert_allclose(info["target"], np.array([6.0, 0.0]), atol=1e-10)

    def test_progress_does_not_move_backward(self):
        wp = np.array([[0.0, 0.0], [20.0, 0.0]])
        manager = PolylineLookahead(wp, lookahead_distance=5.0, final_approach_distance=5.0)
        manager.update(np.array([10.0, 0.0]))
        s1 = manager.s_progress
        manager.update(np.array([8.0, 0.0]))
        s2 = manager.s_progress
        self.assertGreaterEqual(s2, s1)

if __name__ == "__main__":
    unittest.main()
