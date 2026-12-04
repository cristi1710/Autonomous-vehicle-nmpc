import argparse
import json
from pathlib import Path

KEYS = [
    ("final_distance_m", "Final distance [m]"),
    ("final_speed_mps", "Final speed [m/s]"),
    ("min_road_margin_m", "Min road margin [m]"),
    ("mean_solve_time_ms", "Mean solve [ms]"),
    ("p95_solve_time_ms", "P95 solve [ms]"),
    ("deadline_compliance", "Deadline compliance"),
    ("max_abs_accel_rate_mps3", "Max accel rate [m/s^3]"),
    ("max_abs_steer_rate_degps", "Max steer rate [deg/s]"),
]

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def format_value(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--first-name", default="Version A")
    parser.add_argument("--second-name", default="Version B")
    args = parser.parse_args()

    first_metrics = read_json(args.first)
    second_metrics = read_json(args.second)

    print(f"| Metric | {args.first_name} | {args.second_name} |")

    for metric_key, metric_label in KEYS:
        first_value = first_metrics.get(metric_key)
        second_value = second_metrics.get(metric_key)
        first_text = format_value(first_value)
        second_text = format_value(second_value)
        print(f"| {metric_label} | {first_text} | {second_text} |")

if __name__ == "__main__":
    main()
