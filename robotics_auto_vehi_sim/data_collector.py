from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from geometry_msgs.msg import Twist
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from robotics_auto_vehi_sim.ml.preprocessing import scan_column_names


class LidarDataCollector(Node):
    def __init__(self) -> None:
        super().__init__("lidar_data_collector")
        self.declare_parameter("output_dir", "data/recordings")
        self.declare_parameter("file_prefix", "keyboard_lidar_run")
        self.declare_parameter("expected_points", 360)
        self.declare_parameter("frame_stride", 1)

        self.output_dir = Path(self.get_parameter("output_dir").value)
        self.file_prefix = str(self.get_parameter("file_prefix").value)
        self.expected_points = int(self.get_parameter("expected_points").value)
        self.frame_stride = max(1, int(self.get_parameter("frame_stride").value))

        self.latest_cmd = Twist()
        self.recording_enabled = False
        self.frame_counter = 0
        self.current_file = None
        self.current_writer = None
        self.current_path = None

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Bool, "/recording_enabled", self._on_recording_state, 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.latest_cmd = msg

    def _on_recording_state(self, msg: Bool) -> None:
        new_state = bool(msg.data)
        if new_state and not self.recording_enabled:
            self._start_recording()
        elif not new_state and self.recording_enabled:
            self._stop_recording()
        self.recording_enabled = new_state

    def _start_recording(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_path = self.output_dir / f"{self.file_prefix}_{timestamp}.csv"
        self.current_file = self.current_path.open("w", newline="")
        self.current_writer = csv.writer(self.current_file)
        header = scan_column_names(self.expected_points) + ["linear_x", "angular_z"]
        self.current_writer.writerow(header)
        self.get_logger().info(f"Recording LiDAR frames to {self.current_path}")

    def _stop_recording(self) -> None:
        if self.current_file is not None:
            self.current_file.close()
            self.get_logger().info(f"Saved dataset to {self.current_path}")
        self.current_file = None
        self.current_writer = None
        self.current_path = None

    def _resample_ranges(self, ranges: list[float], fallback_range: float) -> np.ndarray:
        values = np.asarray(ranges, dtype=float)
        values[~np.isfinite(values)] = fallback_range
        values = np.clip(values, 0.0, fallback_range)

        if values.size == self.expected_points:
            return values

        source_idx = np.linspace(0.0, 1.0, num=values.size, endpoint=False)
        target_idx = np.linspace(0.0, 1.0, num=self.expected_points, endpoint=False)
        return np.interp(target_idx, source_idx, values)

    def _on_scan(self, msg: LaserScan) -> None:
        if not self.recording_enabled or self.current_writer is None:
            return

        self.frame_counter += 1
        if self.frame_counter % self.frame_stride != 0:
            return

        if not msg.ranges:
            return

        fallback_range = float(msg.range_max) if msg.range_max > 0.0 else 8.0
        scan_values = self._resample_ranges(list(msg.ranges), fallback_range=fallback_range)

        row = scan_values.round(4).tolist()
        row.append(round(float(self.latest_cmd.linear.x), 4))
        row.append(round(float(self.latest_cmd.angular.z), 4))
        self.current_writer.writerow(row)

    def destroy_node(self):
        self._stop_recording()
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = LidarDataCollector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

