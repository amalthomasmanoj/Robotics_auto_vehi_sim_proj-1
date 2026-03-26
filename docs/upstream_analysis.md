# Upstream Repository Analysis

This project is built after a close audit of `andynguyencoding/lidar_robotcar`, but it fixes a few important inconsistencies in the original codebase.

## What the original repo actually is

The upstream repository is primarily a Raspberry Pi LiDAR car project, not a clean ROS/Gazebo package. The main runtime path is:

1. `pi_car.py`
   - Reads joystick input through `joystickmodule.py`
   - Drives the motors through `motormodule.py`
   - Starts or stops recording through `lidar_control.py`
   - Switches into a basic autonomous mode using `mldriver.py`
2. `lidar_control.py`
   - Reads one LiDAR frame at a time from `rplidar.py`
   - Appends the current steering command to each frame
3. `mldriver.py`
   - Loads a pickled model
   - Extracts only a hardcoded set of feature indices
   - Predicts steering from a 360-point LiDAR frame
4. `visualizer/`
   - Provides a GUI for frame inspection, label cleanup, data augmentation, and model browsing
5. `notebooks/`
   - Contains the baseline Random Forest notebook and a newer multi-model notebook

## Data format used upstream

The dominant dataset shape in the repository is:

- `360` LiDAR points
- `1` target column for angular velocity / turn
- Total: `361` columns

Newer simulation CSV files add headers like `lidar_0 ... lidar_359, angular_velocity`, but the learning target is still angular steering.

## Exact baseline model from the upstream repo

The original baseline training notebook uses this pipeline:

1. Load raw LiDAR frames.
2. Replace zero values by averaging nearby valid readings.
3. Mirror the LiDAR frame horizontally to create augmented samples.
4. Negate the steering label for mirrored samples.
5. Split train / test with `test_size=0.25` and `random_state=40`.
6. Run `SelectKBest(f_regression, k=30)`.
7. Train `RandomForestRegressor(n_estimators=200, random_state=42)`.

That notebook reports an `R²` around `0.9079` on its test split.

## Newer upstream model notebook

The newer notebook expands the feature space from `360` raw beams to `369` features by adding:

- mean distance
- std distance
- min distance
- max distance
- median distance
- front minimum
- back minimum
- left minimum
- right minimum

It compares these model families:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest
- Gradient Boosting
- MLPRegressor
- SVR

Observed notebook results on the upstream simulation dataset:

- Best untuned model: `Gradient Boosting`, test `R² ~= 0.5506`
- Close second: `Random Forest`, test `R² ~= 0.5433`
- Tuned winner: `Gradient Boosting (Tuned)`, test `R² ~= 0.5773`

## Problems in the upstream implementation

These are the main issues worth fixing:

1. Feature-index drift
   - `mldriver.py` and `config.py` hardcode one 30-feature subset.
   - The training notebook output shows a different selected subset.
   - This can silently break inference if the saved model and hardcoded indices do not match.
2. Old and new pipelines coexist
   - The repo contains both a raw-beam + KBest Random Forest path and a newer engineered-feature multi-model path.
   - The runtime side does not cleanly choose one source of truth.
3. Hardware-first architecture
   - The project depends on joystick input and Raspberry Pi GPIO.
   - That makes it awkward to reuse for cloud simulation.
4. Model packaging is inconsistent
   - Some code saves only the estimator.
   - Other code saves model metadata and preprocessing pieces.

## How this repo responds to that analysis

This repo keeps the upstream strengths while fixing the weak spots:

- preserves the original Random Forest + `SelectKBest` baseline as a first-class trainer
- includes the same wider model family as the upstream GUI notebook
- adds extra tree-based models for comparison
- saves complete model bundles for inference
- removes joystick dependency and replaces it with keyboard teleop
- rebuilds the runtime around Gazebo simulation instead of GPIO motor control

