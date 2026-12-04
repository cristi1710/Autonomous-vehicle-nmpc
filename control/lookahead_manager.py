import numpy as np

class PolylineLookahead:

    def __init__(
        self,
        waypoints,
        lookahead_distance=8.0,
        final_approach_distance=18.0,
        obstacles=None,
        obstacle_inflation=0.0,
        target_search_step=0.5,
    ):
        self.waypoints = np.asarray(waypoints, dtype=float)
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 2:
            raise ValueError("waypoints must have shape (M,2)")
        if len(self.waypoints) < 2:
            raise ValueError("Need at least two waypoints.")

        self.lookahead_distance = float(lookahead_distance)
        self.final_approach_distance = float(final_approach_distance)
        self.obstacles = list(obstacles) if obstacles is not None else []
        self.obstacle_inflation = float(obstacle_inflation)
        self.target_search_step = float(target_search_step)

        self.segments = np.diff(self.waypoints, axis=0)
        self.segment_lengths = np.linalg.norm(self.segments, axis=1)
        if np.any(self.segment_lengths <= 1e-12):
            raise ValueError("Consecutive waypoints must be distinct.")

        self.cumulative = np.concatenate([[0.0], np.cumsum(self.segment_lengths)])
        self.total_length = float(self.cumulative[-1])
        self.s_progress = 0.0

    def _project_to_polyline(self, position):
        position = np.asarray(position, dtype=float)
        closest_squared_distance = np.inf
        closest_progress = 0.0

        for segment_index in range(len(self.segments)):
            segment_start = self.waypoints[segment_index]
            segment_vector = self.segments[segment_index]
            segment_length = self.segment_lengths[segment_index]

            fraction = (
                np.dot(position - segment_start, segment_vector)
                / (segment_length * segment_length)
            )
            fraction = float(np.clip(fraction, 0.0, 1.0))
            projected_position = segment_start + fraction * segment_vector
            squared_distance = float(np.sum((position - projected_position) ** 2))

            if squared_distance < closest_squared_distance:
                closest_squared_distance = squared_distance
                closest_progress = float(
                    self.cumulative[segment_index] + fraction * segment_length
                )

        return closest_progress

    def point_at_s(self, s):
        s = float(np.clip(s, 0.0, self.total_length))
        if s >= self.total_length:
            return self.waypoints[-1].copy()

        segment_index = int(np.searchsorted(self.cumulative, s, side="right") - 1)
        segment_index = min(segment_index, len(self.segments) - 1)
        distance_on_segment = s - self.cumulative[segment_index]
        fraction = distance_on_segment / self.segment_lengths[segment_index]
        return self.waypoints[segment_index] + fraction * self.segments[segment_index]

    def _target_is_blocked(self, target):
        for obs in self.obstacles:
            required = obs.radius + self.obstacle_inflation
            if np.linalg.norm(target - np.array([obs.x, obs.y])) <= required:
                return True
        return False

    def _safe_target_ahead(self, target_s):
        s = float(target_s)
        target = self.point_at_s(s)

        while (
            self._target_is_blocked(target)
            and s < self.total_length
        ):
            s = min(self.total_length, s + self.target_search_step)
            target = self.point_at_s(s)

        return s, target

    def update(self, position):
        projected_s = self._project_to_polyline(position)
        self.s_progress = max(self.s_progress, projected_s)

        remaining = self.total_length - self.s_progress
        final_mode = remaining <= self.final_approach_distance

        if final_mode:
            target_s = self.total_length
            target = self.waypoints[-1].copy()
        else:
            target_s = min(self.total_length, self.s_progress + self.lookahead_distance)
            target_s, target = self._safe_target_ahead(target_s)

        return {
            "target": target,
            "progress_s": self.s_progress,
            "target_s": target_s,
            "remaining": remaining,
            "final_mode": final_mode,
        }
