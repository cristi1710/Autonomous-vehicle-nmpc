import numpy as np
from models.vehicle_model import rk4_step_numpy

def main():
    x0 = np.array([0.0, 0.0, 0.0, 10.0])
    x1 = rk4_step_numpy(x0, np.array([0.0, 0.0]))
    x2 = rk4_step_numpy(x0, np.array([2.0, 0.0]))
    print("Case 1:", x1)
    print("Expected: [1.0, 0.0, 0.0, 10.0]")
    print()
    print("Case 2:", x2)
    print("Expected: [1.01, 0.0, 0.0, 10.2]")

if __name__ == "__main__":
    main()
