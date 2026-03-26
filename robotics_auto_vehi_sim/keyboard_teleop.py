from __future__ import annotations

import select
import sys
import termios
import tty

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


HELP_TEXT = """
Keyboard teleop controls
------------------------
w / x : increase forward / reverse speed
a / d : steer left / right
c     : center steering
space : stop
r     : toggle dataset recording
m     : toggle autonomy mode
q     : quit teleop
"""


class KeyboardTeleop(Node):
    def __init__(self) -> None:
        super().__init__("keyboard_teleop")
        self.declare_parameter("speed_step", 0.05)
        self.declare_parameter("turn_step", 0.10)
        self.declare_parameter("max_speed", 0.60)
        self.declare_parameter("max_turn", 1.20)
        self.declare_parameter("publish_rate_hz", 10.0)

        self.speed_step = float(self.get_parameter("speed_step").value)
        self.turn_step = float(self.get_parameter("turn_step").value)
        self.max_speed = float(self.get_parameter("max_speed").value)
        self.max_turn = float(self.get_parameter("max_turn").value)
        publish_rate = float(self.get_parameter("publish_rate_hz").value)

        self.manual_publisher = self.create_publisher(Twist, "/cmd_vel_manual", 10)
        self.recording_publisher = self.create_publisher(Bool, "/recording_enabled", 10)
        self.autonomy_publisher = self.create_publisher(Bool, "/autonomy_enabled", 10)

        self.linear_x = 0.0
        self.angular_z = 0.0
        self.recording_enabled = False
        self.autonomy_enabled = False
        self.should_shutdown = False

        self.create_timer(1.0 / publish_rate, self._timer_callback)
        self.get_logger().info(HELP_TEXT)

    def _read_key(self) -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not ready:
            return None
        return sys.stdin.read(1)

    def _handle_key(self, key: str) -> None:
        if key == "w":
            self.linear_x = min(self.linear_x + self.speed_step, self.max_speed)
        elif key == "x":
            self.linear_x = max(self.linear_x - self.speed_step, -self.max_speed)
        elif key == "a":
            self.angular_z = min(self.angular_z + self.turn_step, self.max_turn)
        elif key == "d":
            self.angular_z = max(self.angular_z - self.turn_step, -self.max_turn)
        elif key == "c":
            self.angular_z = 0.0
        elif key == " ":
            self.linear_x = 0.0
            self.angular_z = 0.0
        elif key == "r":
            self.recording_enabled = not self.recording_enabled
            self.get_logger().info(f"Recording {'enabled' if self.recording_enabled else 'disabled'}")
        elif key == "m":
            self.autonomy_enabled = not self.autonomy_enabled
            if self.autonomy_enabled:
                self.linear_x = 0.0
                self.angular_z = 0.0
            self.get_logger().info(f"Autonomy {'enabled' if self.autonomy_enabled else 'disabled'}")
        elif key == "q":
            self.should_shutdown = True

    def _publish_manual_twist(self) -> None:
        msg = Twist()
        if not self.autonomy_enabled:
            msg.linear.x = float(self.linear_x)
            msg.angular.z = float(self.angular_z)
        self.manual_publisher.publish(msg)

    def _publish_state(self) -> None:
        recording_msg = Bool()
        recording_msg.data = self.recording_enabled
        self.recording_publisher.publish(recording_msg)

        autonomy_msg = Bool()
        autonomy_msg.data = self.autonomy_enabled
        self.autonomy_publisher.publish(autonomy_msg)

    def _timer_callback(self) -> None:
        while True:
            key = self._read_key()
            if key is None:
                break
            self._handle_key(key)

        self._publish_manual_twist()
        self._publish_state()

        if self.should_shutdown:
            self.get_logger().info("Shutting down keyboard teleop.")
            rclpy.shutdown()


def main() -> None:
    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    rclpy.init()
    node = KeyboardTeleop()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)


if __name__ == "__main__":
    main()

