from __future__ import annotations

from pathlib import Path
import time

from geometry_msgs.msg import Twist
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from robotics_auto_vehi_sim.ml.inference import load_model_bundle, predict_angular_velocity


class AutonomyNode(Node):
    def __init__(self) -> None:
        super().__init__("autonomy_node")
        self.declare_parameter("model_path", "")
        self.declare_parameter("prediction_interval_sec", 0.12)
        self.declare_parameter("constant_linear_speed", 0.35)
        self.declare_parameter("max_abs_turn", 1.20)
        self.declare_parameter("emergency_stop_distance", 0.45)
        self.declare_parameter("front_sector_degrees", 40.0)

        self.model_path = str(self.get_parameter("model_path").value)
        self.prediction_interval_sec = float(self.get_parameter("prediction_interval_sec").value)
        self.constant_linear_speed = float(self.get_parameter("constant_linear_speed").value)
        self.max_abs_turn = float(self.get_parameter("max_abs_turn").value)
        self.emergency_stop_distance = float(self.get_parameter("emergency_stop_distance").value)
        self.front_sector_degrees = float(self.get_parameter("front_sector_degrees").value)

        self.autonomy_enabled = False
        self.last_prediction_time = 0.0
        self.latest_prediction = Twist()
        self.model_bundle = None

        if self.model_path:
            self._load_bundle(self.model_path)
        else:
            self.get_logger().warning("No model_path configured yet. Autonomy will stay idle.")

        self.publisher = self.create_publisher(Twist, "/cmd_vel_auto", 10)
        self.create_subscription(Bool, "/autonomy_enabled", self._on_autonomy_state, 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)

    def _load_bundle(self, model_path: str) -> None:
        candidate = Path(model_path)
        if not candidate.exists():
            self.get_logger().warning(f"Model bundle not found: {candidate}")
            return
        self.model_bundle = load_model_bundle(candidate)
        self.get_logger().info(
            f"Loaded {self.model_bundle.get('model_name', 'model')} from {candidate}"
        )

    def _on_autonomy_state(self, msg: Bool) -> None:
        self.autonomy_enabled = bool(msg.data)
        if not self.autonomy_enabled:
            self.publisher.publish(Twist())

    def _resample_scan(self, ranges: list[float], range_max: float, expected_points: int) -> np.ndarray:
        values = np.asarray(ranges, dtype=float)
        values[~np.isfinite(values)] = range_max
        values = np.clip(values, 0.0, range_max)

        if values.size == expected_points:
            return values

        src = np.linspace(0.0, 1.0, num=values.size, endpoint=False)
        dst = np.linspace(0.0, 1.0, num=expected_points, endpoint=False)
        return np.interp(dst, src, values)

    def _front_min(self, scan_values: np.ndarray) -> float:
        sector_width = max(1, int(self.front_sector_degrees))
        left = scan_values[:sector_width]
        right = scan_values[-sector_width:]
        return float(np.min(np.concatenate([left, right])))

    def _turn_away_from_obstacle(self, scan_values: np.ndarray) -> float:
        left_clearance = float(np.min(scan_values[40:120]))
        right_clearance = float(np.min(scan_values[240:320]))
        return self.max_abs_turn if left_clearance > right_clearance else -self.max_abs_turn

    def _on_scan(self, msg: LaserScan) -> None:
        if not self.autonomy_enabled or self.model_bundle is None or not msg.ranges:
            return

        now = time.monotonic()
        if now - self.last_prediction_time < self.prediction_interval_sec:
            return
        self.last_prediction_time = now

        scan_count = int(self.model_bundle.get("scan_count", 360))
        range_max = float(msg.range_max) if msg.range_max > 0.0 else 8.0
        scan_values = self._resample_scan(list(msg.ranges), range_max, scan_count)

        cmd = Twist()
        front_min = self._front_min(scan_values)
        if front_min < self.emergency_stop_distance:
            cmd.linear.x = 0.0
            cmd.angular.z = self._turn_away_from_obstacle(scan_values)
        else:
            predicted_turn = predict_angular_velocity(self.model_bundle, scan_values)
            cmd.linear.x = self.constant_linear_speed
            if front_min < self.emergency_stop_distance * 2.0:
                cmd.linear.x *= 0.6
            cmd.angular.z = float(np.clip(predicted_turn, -self.max_abs_turn, self.max_abs_turn))

        self.latest_prediction = cmd
        self.publisher.publish(cmd)


def main() -> None:
    rclpy.init()
    node = AutonomyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

