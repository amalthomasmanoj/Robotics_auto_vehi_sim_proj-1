# AWS and Gazebo Setup

## Recommended target environment

Use an Ubuntu Linux EC2 instance for the actual Gazebo run. This repo is designed around a ROS 2 plus Gazebo workflow, while your Mac is mainly the editing and training machine.

## High-level flow

1. Create an Ubuntu EC2 instance.
2. Install ROS 2 Jazzy.
3. Install Gazebo Harmonic and the `ros_gz` integration packages.
4. Clone this repository into your ROS workspace `src` directory.
5. Build with `colcon build`.
6. Launch the simulation.
7. In a second shell, run keyboard teleop.

## Workspace layout on EC2

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/amalthomasmanoj/Robotics_auto_vehi_sim_proj-1.git
cd ~/ros2_ws
colcon build
source install/setup.bash
```

## Start simulation

```bash
ros2 launch robotics_auto_vehi_sim sim_bringup.launch.py
```

## Start keyboard teleop

Run this in a separate terminal attached to the same machine:

```bash
source ~/ros2_ws/install/setup.bash
ros2 run robotics_auto_vehi_sim keyboard_teleop
```

## Start autonomy mode

First train a model bundle, then pass it into launch:

```bash
ros2 launch robotics_auto_vehi_sim sim_bringup.launch.py \
  enable_autonomy:=true \
  model_path:=/absolute/path/to/enhanced_best_model.joblib
```

## Notes for cloud usage

- If you want the Gazebo GUI remotely, use a graphical remote desktop path on EC2.
- If you only need model training, data cleanup, or report generation, you can do that on your Mac locally.
- Keyboard teleop is intentionally terminal-based so it works over SSH.

