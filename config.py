from dataclasses import dataclass
import math

@dataclass(frozen=True)
class VehicleParams:
    # Škoda Octavia Combi 2024 dimensions [m]
    length: float = 4.698
    width: float = 1.829
    wheelbase: float = 2.686
    front_overhang: float = 0.914
    rear_overhang: float = 1.098

    # Physical limits
    v_min: float = 0.0
    v_max: float = 15.0
    a_min: float = -4.0
    a_max: float = 2.5
    steer_max: float = math.radians(30.0)

    # Actuator-rate limits
    accel_rate_max: float = 6.0               # [m/s^3]
    steer_rate_max: float = math.radians(60)  # [rad/s]

    # Collision model
    safety_margin: float = 0.50

    @property
    def collision_radius(self) -> float:
        return math.hypot(self.length / 2.0, self.width / 2.0)

    @property
    def body_center_offset(self) -> float:
        rear_to_front = self.wheelbase + self.front_overhang
        rear_to_rear = self.rear_overhang
        return 0.5 * (rear_to_front - rear_to_rear)

@dataclass(frozen=True)
class NMPCConfig:
    dt: float = 0.10
    horizon: int = 20

    # Look-ahead
    lookahead_distance: float = 8.0
    final_approach_distance: float = 26.0
    target_search_step: float = 0.5

    # Simplified road corridor
    road_y_min: float = -4.0
    road_y_max: float = 9.0
    road_safety_buffer: float = 0.25

    # Cost normalization
    position_scale: float = 10.0
    accel_scale: float = 4.0
    steer_scale: float = math.radians(30.0)
    delta_accel_scale: float = 1.0
    delta_steer_scale: float = math.radians(6.0)

    # Objective weights
    w_position: float = 6.0
    w_heading: float = 1.0
    w_progress: float = 2.0
    w_accel: float = 0.10
    w_steer: float = 0.10
    w_delta_accel: float = 0.85
    w_delta_steer: float = 1.10
    w_terminal_position: float = 55.0
    w_capture_position: float = 30.0
    w_capture_speed: float = 1.5
    w_terminal_speed: float = 25.0
    w_final_speed_profile: float = 15.0

    # Final stopping profile
    comfortable_decel: float = 1.0
    capture_distance: float = 8.0

    # Completion
    final_position_tolerance: float = 1.25
    final_speed_tolerance: float = 0.50

    # Simulation
    max_sim_steps: int = 450
    stagnation_window_steps: int = 20
    stagnation_speed_threshold: float = 0.05
    stagnation_control_threshold: float = 0.05

VEHICLE = VehicleParams()
NMPC = NMPCConfig()
