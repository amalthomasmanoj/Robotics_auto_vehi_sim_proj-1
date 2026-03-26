from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


PACKAGE_NAME = "robotics_auto_vehi_sim"


def generate_launch_description() -> LaunchDescription:
    world_arg = DeclareLaunchArgument("world", default_value="maze_arena.sdf")
    default_model_path = PathJoinSubstitution(
        [FindPackageShare(PACKAGE_NAME), "artifacts", "models", "enhanced_best_model.joblib"]
    )
    model_path_arg = DeclareLaunchArgument("model_path", default_value=default_model_path)
    enable_autonomy_arg = DeclareLaunchArgument("enable_autonomy", default_value="false")

    world_path = PathJoinSubstitution(
        [FindPackageShare(PACKAGE_NAME), "worlds", LaunchConfiguration("world")]
    )
    robot_model_path = PathJoinSubstitution(
        [FindPackageShare(PACKAGE_NAME), "models", "robotcar", "model.sdf"]
    )
    bridge_config = PathJoinSubstitution(
        [FindPackageShare(PACKAGE_NAME), "config", "bridge_topics.yaml"]
    )
    collector_config = PathJoinSubstitution(
        [FindPackageShare(PACKAGE_NAME), "config", "collector.yaml"]
    )
    autonomy_config = PathJoinSubstitution(
        [FindPackageShare(PACKAGE_NAME), "config", "autonomy.yaml"]
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                PathJoinSubstitution(
                    [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]
                )
            ]
        ),
        launch_arguments={"gz_args": [world_path, " -r"]}.items(),
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name",
            "robotcar",
            "-file",
            robot_model_path,
            "-x",
            "0.0",
            "-y",
            "0.0",
            "-z",
            "0.12",
        ],
        output="screen",
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[bridge_config],
        output="screen",
    )

    mux = Node(
        package=PACKAGE_NAME,
        executable="cmd_mux",
        output="screen",
    )

    collector = Node(
        package=PACKAGE_NAME,
        executable="data_collector",
        parameters=[collector_config],
        output="screen",
    )

    autonomy = Node(
        package=PACKAGE_NAME,
        executable="autonomy_node",
        parameters=[
            autonomy_config,
            {"model_path": LaunchConfiguration("model_path")},
        ],
        condition=IfCondition(LaunchConfiguration("enable_autonomy")),
        output="screen",
    )

    return LaunchDescription(
        [
            world_arg,
            model_path_arg,
            enable_autonomy_arg,
            gazebo,
            spawn_robot,
            bridge,
            mux,
            collector,
            autonomy,
        ]
    )
