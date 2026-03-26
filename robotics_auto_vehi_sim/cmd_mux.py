from __future__ import annotations

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class CmdMux(Node):
    def __init__(self) -> None:
        super().__init__("cmd_mux")
        self.manual_twist = Twist()
        self.auto_twist = Twist()
        self.autonomy_enabled = False

        self.publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Twist, "/cmd_vel_manual", self._on_manual_twist, 10)
        self.create_subscription(Twist, "/cmd_vel_auto", self._on_auto_twist, 10)
        self.create_subscription(Bool, "/autonomy_enabled", self._on_autonomy_state, 10)
        self.create_timer(0.05, self._publish_muxed_twist)

    def _on_manual_twist(self, msg: Twist) -> None:
        self.manual_twist = msg

    def _on_auto_twist(self, msg: Twist) -> None:
        self.auto_twist = msg

    def _on_autonomy_state(self, msg: Bool) -> None:
        self.autonomy_enabled = bool(msg.data)

    def _publish_muxed_twist(self) -> None:
        output = self.auto_twist if self.autonomy_enabled else self.manual_twist
        self.publisher.publish(output)


def main() -> None:
    rclpy.init()
    node = CmdMux()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

