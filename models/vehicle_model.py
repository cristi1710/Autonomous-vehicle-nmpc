import casadi as ca
import numpy as np

from config import VEHICLE, NMPC, VehicleParams

def continuous_dynamics(x, u, vehicle: VehicleParams = VEHICLE):
    psi = x[2]
    v = x[3]
    a = u[0]
    delta = u[1]

    return ca.vertcat(
        v * ca.cos(psi),
        v * ca.sin(psi),
        (v / vehicle.wheelbase) * ca.tan(delta),
        a,
    )

def rk4_step(x, u, dt: float = NMPC.dt, vehicle: VehicleParams = VEHICLE):
    # The control u stays constant during this sampling interval.
    k1 = continuous_dynamics(x, u, vehicle)
    k2 = continuous_dynamics(x + 0.5 * dt * k1, u, vehicle)
    k3 = continuous_dynamics(x + 0.5 * dt * k2, u, vehicle)
    k4 = continuous_dynamics(x + dt * k3, u, vehicle)
    return x + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

def make_discrete_dynamics(dt: float = NMPC.dt, vehicle: VehicleParams = VEHICLE):
    x = ca.MX.sym("x", 4)
    u = ca.MX.sym("u", 2)
    return ca.Function(
        "F_rk4",
        [x, u],
        [rk4_step(x, u, dt, vehicle)],
        ["x", "u"],
        ["x_next"],
    )

def continuous_dynamics_numpy(x, u, vehicle: VehicleParams = VEHICLE):
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    psi = x[2]
    v = x[3]
    a = u[0]
    delta = u[1]
    return np.array([
        v * np.cos(psi),
        v * np.sin(psi),
        (v / vehicle.wheelbase) * np.tan(delta),
        a,
    ], dtype=float)

def rk4_step_numpy(x, u, dt: float = NMPC.dt, vehicle: VehicleParams = VEHICLE):
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    k1 = continuous_dynamics_numpy(x, u, vehicle)
    k2 = continuous_dynamics_numpy(x + 0.5 * dt * k1, u, vehicle)
    k3 = continuous_dynamics_numpy(x + 0.5 * dt * k2, u, vehicle)
    k4 = continuous_dynamics_numpy(x + dt * k3, u, vehicle)
    return x + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

def body_center_symbolic(x, vehicle: VehicleParams = VEHICLE):
    psi = x[2]
    d = vehicle.body_center_offset
    return ca.vertcat(
        x[0] + d * ca.cos(psi),
        x[1] + d * ca.sin(psi),
    )

def body_center_numpy(x, vehicle: VehicleParams = VEHICLE):
    x = np.asarray(x, dtype=float)
    d = vehicle.body_center_offset
    return np.array([
        x[0] + d * np.cos(x[2]),
        x[1] + d * np.sin(x[2]),
    ], dtype=float)

def body_corners_symbolic(x, vehicle: VehicleParams = VEHICLE):
    psi = x[2]
    c = ca.cos(psi)
    s = ca.sin(psi)
    front = vehicle.wheelbase + vehicle.front_overhang
    rear = -vehicle.rear_overhang
    half_w = vehicle.width / 2.0
    # Corner coordinates relative to the rear axle, before rotating by psi.
    local = [
        (front, +half_w),
        (front, -half_w),
        (rear, -half_w),
        (rear, +half_w),
    ]
    cols = []
    for lx, ly in local:
        gx = x[0] + c*lx - s*ly
        gy = x[1] + s*lx + c*ly
        cols.append(ca.vertcat(gx, gy))
    return ca.horzcat(*cols)

def body_corners_numpy(x, vehicle: VehicleParams = VEHICLE):
    x = np.asarray(x, dtype=float)
    X, Y, psi, _ = x
    front = vehicle.wheelbase + vehicle.front_overhang
    rear = -vehicle.rear_overhang
    half_w = vehicle.width / 2.0
    local = np.array([
        [front, +half_w],
        [front, -half_w],
        [rear, -half_w],
        [rear, +half_w],
    ], dtype=float)
    c = np.cos(psi)
    s = np.sin(psi)
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([X, Y])
