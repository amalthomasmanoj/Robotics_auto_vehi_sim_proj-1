#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robotics_auto_vehi_sim.ml.preprocessing import scan_column_names


def build_demo_frame(rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    left_clearance = rng.uniform(0.6, 3.5)
    right_clearance = rng.uniform(0.6, 3.5)
    front_clearance = rng.uniform(0.5, 4.5)
    back_clearance = rng.uniform(1.0, 5.0)

    scan = np.zeros(360, dtype=float)
    scan[0:45] = front_clearance + rng.normal(0.0, 0.08, 45)
    scan[315:360] = front_clearance + rng.normal(0.0, 0.08, 45)
    scan[45:135] = left_clearance + rng.normal(0.0, 0.08, 90)
    scan[135:225] = back_clearance + rng.normal(0.0, 0.10, 90)
    scan[225:315] = right_clearance + rng.normal(0.0, 0.08, 90)

    if rng.random() < 0.55:
        obstacle_center = rng.integers(0, 360)
        obstacle_width = rng.integers(6, 18)
        obstacle_depth = rng.uniform(0.3, 1.4)
        for offset in range(-obstacle_width, obstacle_width + 1):
            scan[(obstacle_center + offset) % 360] = obstacle_depth + abs(offset) * 0.01

    scan = np.clip(scan, 0.12, 8.0)

    front_left = np.min(np.concatenate([scan[0:30], scan[30:60]]))
    front_right = np.min(np.concatenate([scan[300:330], scan[330:360]]))
    front_min = np.min(np.concatenate([scan[0:30], scan[330:360]]))

    angular_z = np.clip((front_left - front_right) * 0.55, -1.2, 1.2)
    if front_min < 1.0:
        safer_direction = np.sign(front_left - front_right) or 1.0
        angular_z = np.clip(angular_z + safer_direction * (1.0 - front_min) * 0.7, -1.2, 1.2)

    linear_x = float(np.clip(0.15 + front_min * 0.12, 0.15, 0.55))

    invalid_count = rng.integers(0, 5)
    if invalid_count:
        invalid_indices = rng.choice(360, size=invalid_count, replace=False)
        scan[invalid_indices] = 0.0

    return scan, linear_x, float(angular_z)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic LiDAR driving dataset.")
    parser.add_argument(
        "--samples",
        type=int,
        default=1600,
        help="Number of frames to generate.",
    )
    parser.add_argument(
        "--output",
        default="data/samples/demo_keyboard_run.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    for _ in range(args.samples):
        scan, linear_x, angular_z = build_demo_frame(rng)
        row = dict(zip(scan_column_names(), np.round(scan, 4)))
        row["linear_x"] = round(linear_x, 4)
        row["angular_z"] = round(angular_z, 4)
        rows.append(row)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Wrote {len(rows)} samples to {output_path}")


if __name__ == "__main__":
    main()
