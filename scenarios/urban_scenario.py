from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class CircularObstacle:
    x: float
    y: float
    radius: float

WAYPOINTS = np.array([
    [0.0, 0.0],
    [15.0, 0.0],
    [30.0, 5.0],
    [45.0, 5.0],
    [60.0, 0.0],
], dtype=float)

OBSTACLES = [
    CircularObstacle(22.0, 1.0, 0.75),
    CircularObstacle(37.0, 5.5, 0.80),
    CircularObstacle(51.0, 2.0, 0.70),
]

INITIAL_STATE = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
