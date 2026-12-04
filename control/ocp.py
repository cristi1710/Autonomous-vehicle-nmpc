import casadi as ca
import numpy as np

from config import NMPC, VEHICLE
from models.vehicle_model import (
    body_center_symbolic,
    body_corners_symbolic,
    make_discrete_dynamics,
)

class NMPCProblem:
    def __init__(self, obstacles, vehicle=VEHICLE, cfg=NMPC):
        self.vehicle = vehicle
        self.cfg = cfg
        self.obstacles = list(obstacles)
        self.opti = ca.Opti()
        N = cfg.horizon

        # X: 4 rows [X,Y,psi,v]; U: 2 rows [acceleration,steering].
        self.X = self.opti.variable(4, N + 1)
        self.U = self.opti.variable(2, N)

        # Parameters stay fixed during one solve and update between MPC steps.
        self.x0_p = self.opti.parameter(4)
        self.target_p = self.opti.parameter(2)
        self.u_prev_p = self.opti.parameter(2)
        self.final_mode_p = self.opti.parameter()
        self.capture_mode_p = self.opti.parameter()

        self.F = make_discrete_dynamics(cfg.dt, vehicle)
        self._add_constraints()
        self.cost = self._build_cost()
        self.opti.minimize(self.cost)

        self.opti.solver("ipopt", {
            "expand": True,
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "max_iter": 300,
                "tol": 1e-6,
                "acceptable_tol": 1e-4,
                "warm_start_init_point": "yes",
            },
        })

    def _add_constraints(self):
        N = self.cfg.horizon
        dt = self.cfg.dt
        opti = self.opti

        opti.subject_to(self.X[:, 0] == self.x0_p)

        for k in range(N):
            x_next = self.F(x=self.X[:, k], u=self.U[:, k])["x_next"]
            opti.subject_to(self.X[:, k + 1] == x_next)

        opti.subject_to(opti.bounded(self.vehicle.v_min, self.X[3, :], self.vehicle.v_max))
        opti.subject_to(opti.bounded(self.vehicle.a_min, self.U[0, :], self.vehicle.a_max))
        opti.subject_to(opti.bounded(-self.vehicle.steer_max, self.U[1, :], self.vehicle.steer_max))

        # Avoid large changes between commands (including the first command).
        max_da = self.vehicle.accel_rate_max * dt
        max_ddelta = self.vehicle.steer_rate_max * dt
        opti.subject_to(opti.bounded(-max_da, self.U[0, 0] - self.u_prev_p[0], max_da))
        opti.subject_to(opti.bounded(-max_ddelta, self.U[1, 0] - self.u_prev_p[1], max_ddelta))
        for k in range(1, N):
            opti.subject_to(opti.bounded(-max_da, self.U[0, k] - self.U[0, k - 1], max_da))
            opti.subject_to(opti.bounded(-max_ddelta, self.U[1, k] - self.U[1, k - 1], max_ddelta))

        # Road limits apply to all four vehicle corners, not only its center.
        for k in range(N + 1):
            corners = body_corners_symbolic(self.X[:, k], self.vehicle)
            for j in range(4):
                opti.subject_to(opti.bounded(
                    self.cfg.road_y_min + self.cfg.road_safety_buffer,
                    corners[1, j],
                    self.cfg.road_y_max - self.cfg.road_safety_buffer,
                ))

        # Conservative collision envelope: center distance >= summed radii.
        for k in range(N + 1):
            center = body_center_symbolic(self.X[:, k], self.vehicle)
            for obs in self.obstacles:
                required = self.vehicle.collision_radius + obs.radius + self.vehicle.safety_margin
                dx = center[0] - obs.x
                dy = center[1] - obs.y
                opti.subject_to(dx * dx + dy * dy >= required * required)

    def _build_cost(self):
        cfg = self.cfg
        N = cfg.horizon

        dx0 = self.target_p[0] - self.x0_p[0]
        dy0 = self.target_p[1] - self.x0_p[1]
        initial_distance = ca.sqrt(dx0 * dx0 + dy0 * dy0 + 1e-6)

        J = 0.0
        previous_a = self.u_prev_p[0]
        previous_delta = self.u_prev_p[1]

        for k in range(N):
            px = self.X[0, k]
            py = self.X[1, k]
            psi = self.X[2, k]
            v = self.X[3, k]
            a = self.U[0, k]
            delta = self.U[1, k]

            dx = self.target_p[0] - px
            dy = self.target_p[1] - py
            dist = ca.sqrt(dx * dx + dy * dy + 1e-6)

            pos_cost = (dist / cfg.position_scale) ** 2
            dir_x, dir_y = dx / dist, dy / dist
            heading_cost = 1.0 - (ca.cos(psi) * dir_x + ca.sin(psi) * dir_y)
            progress = (initial_distance - dist) / cfg.position_scale

            control_cost = (
                cfg.w_accel * (a / cfg.accel_scale) ** 2
                + cfg.w_steer * (delta / cfg.steer_scale) ** 2
            )
            da = a - previous_a
            ddelta = delta - previous_delta
            smooth_cost = (
                cfg.w_delta_accel * (da / cfg.delta_accel_scale) ** 2
                + cfg.w_delta_steer * (ddelta / cfg.delta_steer_scale) ** 2
            )

            # Near the goal, the target speed decreases with remaining distance.
            v_stop = ca.sqrt(2.0 * cfg.comfortable_decel * dist)
            v_ref_final = ca.fmin(self.vehicle.v_max, v_stop)
            final_speed_profile_cost = ((v - v_ref_final) / self.vehicle.v_max) ** 2

            J += (
                cfg.w_position * pos_cost
                + cfg.w_heading * heading_cost
                - cfg.w_progress * progress
                + control_cost
                + smooth_cost
                + self.final_mode_p * cfg.w_final_speed_profile * final_speed_profile_cost
            )
            previous_a, previous_delta = a, delta

        dxN = self.target_p[0] - self.X[0, N]
        dyN = self.target_p[1] - self.X[1, N]
        distN = ca.sqrt(dxN * dxN + dyN * dyN + 1e-6)
        J += cfg.w_terminal_position * (distN / cfg.position_scale) ** 2
        J += self.final_mode_p * cfg.w_terminal_speed * (self.X[3, N] / self.vehicle.v_max) ** 2
        J += self.capture_mode_p * cfg.w_capture_position * (distN / cfg.final_position_tolerance) ** 2
        J += self.capture_mode_p * cfg.w_capture_speed * (self.X[3, N] / cfg.final_speed_tolerance) ** 2
        return J

    def set_parameters(self, state, target, previous_control, final_mode=False, capture_mode=False):
        self.opti.set_value(self.x0_p, np.asarray(state, dtype=float))
        self.opti.set_value(self.target_p, np.asarray(target, dtype=float))
        self.opti.set_value(self.u_prev_p, np.asarray(previous_control, dtype=float))
        self.opti.set_value(self.final_mode_p, 1.0 if final_mode else 0.0)
        self.opti.set_value(self.capture_mode_p, 1.0 if capture_mode else 0.0)

    def set_initial_guess(self, X_guess, U_guess, lam_g_guess=None):
        self.opti.set_initial(self.X, X_guess)
        self.opti.set_initial(self.U, U_guess)
        if lam_g_guess is not None:
            self.opti.set_initial(self.opti.lam_g, lam_g_guess)
