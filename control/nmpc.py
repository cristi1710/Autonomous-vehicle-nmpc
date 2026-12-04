import time
import numpy as np

from config import VEHICLE, NMPC
from control.ocp import NMPCProblem
from models.vehicle_model import rk4_step_numpy

def rate_limited_fallback(state, previous_control, vehicle=VEHICLE, cfg=NMPC):
    # Fallback cannot guarantee collision avoidance.
    state = np.asarray(state, dtype=float)
    previous = np.asarray(previous_control, dtype=float)
    if state.shape != (4,) or previous.shape != (2,):
        raise ValueError("Expected state shape (4,) and previous_control shape (2,)")

    actuator_min = np.array([vehicle.a_min, -vehicle.steer_max])
    actuator_max = np.array([vehicle.a_max, vehicle.steer_max])
    previous = np.clip(previous, actuator_min, actuator_max)

    if state[3] > 1e-6:
        desired_acceleration = max(vehicle.a_min, -1.0)
    else:
        desired_acceleration = 0.0
    desired_control = np.array([desired_acceleration, 0.0])

    # The next command must respect both actuator and rate limits.
    max_change = cfg.dt * np.array([
        vehicle.accel_rate_max, vehicle.steer_rate_max
    ])
    lower_limit = np.maximum(actuator_min, previous - max_change)
    upper_limit = np.minimum(actuator_max, previous + max_change)
    return np.clip(desired_control, lower_limit, upper_limit)

class NMPCController:
    def __init__(self, obstacles, vehicle=VEHICLE, cfg=NMPC, warm_start=True):
        self.vehicle = vehicle
        self.cfg = cfg
        self.problem = NMPCProblem(obstacles, vehicle, cfg)
        self.warm_start = bool(warm_start)
        self.last_X = None
        self.last_U = None
        self.last_lam_g = None

    def _cold_start_guess(self, state):
        N = self.cfg.horizon
        X_guess = np.zeros((4, N + 1))
        U_guess = np.zeros((2, N))
        X_guess[:, 0] = state
        for k in range(N):
            X_guess[:, k + 1] = rk4_step_numpy(
                X_guess[:, k], U_guess[:, k], self.cfg.dt, self.vehicle
            )
        return X_guess, U_guess

    def _shift_warm_start(self, current_state):
        # Reuse the previous prediction, shifted by one control interval.
        state_guess = np.empty_like(self.last_X)
        control_guess = np.empty_like(self.last_U)

        state_guess[:, 0] = current_state
        state_guess[:, 1:-1] = self.last_X[:, 2:]
        state_guess[:, -1] = self.last_X[:, -1]  
        control_guess[:, :-1] = self.last_U[:, 1:]
        control_guess[:, -1] = self.last_U[:, -1]
        return state_guess, control_guess

    def solve(self, state, target, previous_control, final_mode=False, capture_mode=False):
        state = np.asarray(state, dtype=float)
        target = np.asarray(target, dtype=float)
        previous_control = np.asarray(previous_control, dtype=float)

        self.problem.set_parameters(state, target, previous_control, final_mode, capture_mode)

        if (not self.warm_start) or self.last_X is None:
            X_guess, U_guess = self._cold_start_guess(state)
            lam_guess = None
        else:
            X_guess, U_guess = self._shift_warm_start(state)
            # Reuse the previous constraint multipliers as IPOPT's dual guess.
            lam_guess = self.last_lam_g

        self.problem.set_initial_guess(X_guess, U_guess, lam_guess)

        t0 = time.perf_counter()
        try:
            sol = self.problem.opti.solve()
            elapsed = time.perf_counter() - t0

            X_sol = np.asarray(sol.value(self.problem.X), dtype=float)
            U_sol = np.asarray(sol.value(self.problem.U), dtype=float)
            lam_g = np.asarray(sol.value(self.problem.opti.lam_g), dtype=float)

            if self.warm_start:
                self.last_X = X_sol
                self.last_U = U_sol
                self.last_lam_g = lam_g

            stats = self.problem.opti.stats()
            return {
                "success": True,
                "u": U_sol[:, 0].copy(),
                "X": X_sol,
                "U": U_sol,
                "cost": float(sol.value(self.problem.cost)),
                "solve_time": elapsed,
                "iterations": stats.get("iter_count", np.nan),
                "message": "Solve_Succeeded",
            }
        except RuntimeError as exc:
            elapsed = time.perf_counter() - t0
            fallback = rate_limited_fallback(
                state, previous_control, self.vehicle, self.cfg
            )
            return {
                "success": False,
                "u": fallback,
                "X": None,
                "U": None,
                "cost": np.nan,
                "solve_time": elapsed,
                "iterations": np.nan,
                "message": str(exc),
            }

    def reset_warm_start(self):
        self.last_X = None
        self.last_U = None
        self.last_lam_g = None
