# Architecture

## Runtime flow

1. Gazebo publishes `/scan`.
2. `keyboard_teleop` publishes:
   - `/cmd_vel_manual`
   - `/recording_enabled`
   - `/autonomy_enabled`
3. `cmd_mux` selects between manual and autonomous commands and publishes `/cmd_vel`.
4. `data_collector` subscribes to:
   - `/scan`
   - `/cmd_vel`
   - `/recording_enabled`
5. `autonomy_node` subscribes to:
   - `/scan`
   - `/autonomy_enabled`
   - a saved ML model bundle

## Training flow

There are two supported model paths:

### 1. Upstream-style baseline

- zero-value cleanup
- mirror augmentation
- `SelectKBest(k=30)`
- `RandomForestRegressor(n_estimators=200)`

### 2. Enhanced multi-model training

- same raw LiDAR input
- same 9 engineered aggregate features seen in the upstream GUI notebook
- same upstream model family plus extra tree models
- safer saved bundle for runtime inference

## Why the saved bundle matters

The original repo sometimes relied on hardcoded feature indices during inference. This project stores the full preprocessing and model bundle together so the live autonomy node uses the same pipeline that training used.

