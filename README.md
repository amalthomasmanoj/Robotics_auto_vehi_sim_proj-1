# Robotics Auto Vehicle Sim Project

Simulation-first LiDAR robot car project for Gazebo and ROS 2, rebuilt from the ideas in `andynguyencoding/lidar_robotcar` but cleaned up for keyboard teleop, cloud simulation, and safer ML deployment.

## What this repo includes

- Gazebo robot model with a `360`-point LiDAR
- keyboard teleop instead of joystick
- dataset recorder for `/scan` plus `/cmd_vel`
- upstream-style Random Forest baseline
- enhanced multi-model training pipeline
- ROS 2 autonomy node that consumes saved model bundles
- docs for AWS + Gazebo usage

## Why this is different from the upstream repo

The upstream repository is a useful reference, but it mixes old and new pipelines together:

- a Raspberry Pi + joystick + GPIO runtime
- one notebook for `SelectKBest + Random Forest`
- another notebook for engineered features and multiple regressors
- hardcoded feature indices in some inference paths

This repo keeps the same core learning idea, but packages it as a cleaner simulation project:

- simulation-first instead of GPIO-first
- keyboard teleop instead of joystick
- model bundles instead of hardcoded feature lists
- same upstream model family plus extra regressors

## Upstream model coverage preserved here

### Exact baseline preserved

The script below intentionally mirrors the original baseline logic:

```bash
python scripts/train_original_rf.py --dataset data/samples/demo_keyboard_quick.csv
```

That baseline keeps:

- zero-value cleanup
- mirror augmentation
- `SelectKBest(k=30)`
- `RandomForestRegressor(n_estimators=200)`

### Enhanced training stack

The improved trainer keeps the upstream notebook's broader model comparison and adds more tree ensembles:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest
- Gradient Boosting
- Neural Network
- Support Vector Regression
- Extra Trees
- HistGradientBoosting

Run it with:

```bash
python scripts/train_enhanced_models.py --dataset data/samples/demo_keyboard_quick.csv
```

## Quick start for ML work on Mac

Create a local Python environment:

```bash
bash scripts/bootstrap_ml_env.sh
source .venv/bin/activate
```

Generate a demo dataset:

```bash
python scripts/generate_demo_dataset.py
```

Train the original-style baseline:

```bash
python scripts/train_original_rf.py --dataset data/samples/demo_keyboard_quick.csv
```

Train the enhanced stack:

```bash
python scripts/train_enhanced_models.py --dataset data/samples/demo_keyboard_quick.csv
```

Optional small tuning pass on the best enhanced candidates:

```bash
python scripts/train_enhanced_models.py --dataset data/samples/demo_keyboard_quick.csv --tune
```

Run tests:

```bash
pytest
```

## Gazebo workflow on AWS

Clone this repository into a ROS 2 workspace on the EC2 instance and build it with `colcon`.

Start the simulation:

```bash
ros2 launch robotics_auto_vehi_sim sim_bringup.launch.py
```

In a second terminal, run keyboard teleop:

```bash
ros2 run robotics_auto_vehi_sim keyboard_teleop
```

To enable autonomy:

```bash
ros2 launch robotics_auto_vehi_sim sim_bringup.launch.py \
  enable_autonomy:=true \
  model_path:=/absolute/path/to/enhanced_best_model.joblib
```

## Keyboard controls

- `w` / `x`: increase forward / reverse speed
- `a` / `d`: steer left / right
- `c`: center steering
- `space`: stop
- `r`: toggle recording
- `m`: toggle autonomy
- `q`: quit teleop

## Docs

- `docs/upstream_analysis.md`
- `docs/hardware_bom.md`
- `docs/aws_gazebo_setup.md`
- `docs/architecture.md`
