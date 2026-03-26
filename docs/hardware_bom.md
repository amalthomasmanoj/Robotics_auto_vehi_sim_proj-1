# Hardware BOM

## Exact upstream hardware

The upstream repository README points to this physical robot stack:

- Raspberry Pi 4B, preferably `4 GB RAM`
- Slamtec `RPLidar A1` or `RPLidar A2`
- `L298N` motor driver or similar
- two DC motors with wheels
- chassis / frame
- battery pack
- jumper wires
- joystick for manual teleoperation

Optional parts mentioned upstream:

- camera module
- IMU
- ultrasonic sensors
- LED indicators

## Better real-robot BOM

If you later move this project from Gazebo into hardware, this is the cleaner upgrade path:

- Raspberry Pi 5 or Raspberry Pi 4B 8 GB
- Slamtec `RPLidar A2M8` or better
- `TB6612FNG` or a higher-efficiency motor driver instead of `L298N`
- wheel encoders for odometry
- 9-axis IMU
- dedicated 5 V buck converter for the SBC
- separate motor battery rail
- emergency stop switch

## Why the upgraded BOM is better

- `L298N` is common in tutorials but inefficient and wastes power as heat.
- Better motor drivers give cleaner low-speed control.
- Encoders and IMU make future closed-loop navigation much easier.
- A stronger Pi gives more headroom for ROS 2, plotting, logging, and model inference.

## Current repo focus

This repository is simulation-first, so none of that physical hardware is required to get started. The cloud workflow uses keyboard teleop instead of a joystick.

