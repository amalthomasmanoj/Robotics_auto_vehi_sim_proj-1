from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_SCAN_COUNT = 360


def scan_column_names(scan_count: int = DEFAULT_SCAN_COUNT) -> list[str]:
    return [f"scan_{idx}" for idx in range(scan_count)]


def _normalize_columns(df: pd.DataFrame, scan_count: int) -> pd.DataFrame:
    df = df.copy()
    expected_scan_columns = scan_column_names(scan_count)
    header_like = any(str(column).startswith("scan_") for column in df.columns)

    if header_like:
        rename_map = {}
        if "angular_velocity" in df.columns and "angular_z" not in df.columns:
            rename_map["angular_velocity"] = "angular_z"
        if "turn" in df.columns and "angular_z" not in df.columns:
            rename_map["turn"] = "angular_z"
        if rename_map:
            df = df.rename(columns=rename_map)
    else:
        if df.shape[1] == scan_count + 1:
            df.columns = expected_scan_columns + ["angular_z"]
        elif df.shape[1] == scan_count + 2:
            df.columns = expected_scan_columns + ["linear_x", "angular_z"]
        else:
            raise ValueError(
                f"Unsupported dataset shape {df.shape}. "
                f"Expected {scan_count + 1} or {scan_count + 2} columns."
            )

    missing_scan_columns = [column for column in expected_scan_columns if column not in df.columns]
    if missing_scan_columns:
        raise ValueError(f"Dataset is missing scan columns: {missing_scan_columns[:5]}...")

    if "angular_z" not in df.columns:
        raise ValueError("Dataset must contain an angular_z column.")

    if "linear_x" not in df.columns:
        df["linear_x"] = 0.35

    ordered_columns = expected_scan_columns + ["linear_x", "angular_z"]
    return df[ordered_columns]


def load_lidar_dataset(path: str | Path, scan_count: int = DEFAULT_SCAN_COUNT) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    try:
        df = pd.read_csv(path)
        normalized = _normalize_columns(df, scan_count)
    except Exception:
        raw_df = pd.read_csv(path, header=None)
        normalized = _normalize_columns(raw_df, scan_count)

    return normalized


def interpolate_invalid_readings(
    scan_values: Iterable[float],
    fill_value: float = 8.0,
) -> np.ndarray:
    values = np.asarray(list(scan_values), dtype=float).copy()
    invalid_mask = (~np.isfinite(values)) | (values <= 0.0)

    if invalid_mask.all():
        return np.full(values.shape, fill_value, dtype=float)

    if invalid_mask.any():
        indices = np.arange(values.size)
        valid_indices = indices[~invalid_mask]
        valid_values = values[~invalid_mask]

        wrapped_indices = np.concatenate(
            [valid_indices - values.size, valid_indices, valid_indices + values.size]
        )
        wrapped_values = np.concatenate([valid_values, valid_values, valid_values])
        values[invalid_mask] = np.interp(indices[invalid_mask], wrapped_indices, wrapped_values)

    return np.clip(values, 0.05, None)


def clean_scan_matrix(scan_matrix: np.ndarray, fill_value: float = 8.0) -> np.ndarray:
    cleaned_rows = [interpolate_invalid_readings(row, fill_value=fill_value) for row in scan_matrix]
    return np.asarray(cleaned_rows, dtype=float)


def concatenate_with_mirror_augmentation(
    dataset: pd.DataFrame,
    scan_count: int = DEFAULT_SCAN_COUNT,
) -> pd.DataFrame:
    scan_cols = scan_column_names(scan_count)
    scans = dataset[scan_cols].to_numpy(dtype=float)
    mirrored = np.flip(scans, axis=1)

    augmented = pd.DataFrame(mirrored, columns=scan_cols)
    augmented["linear_x"] = dataset["linear_x"].to_numpy(dtype=float)
    augmented["angular_z"] = -dataset["angular_z"].to_numpy(dtype=float)

    return pd.concat([dataset.reset_index(drop=True), augmented], ignore_index=True)


def engineer_features(scan_matrix: np.ndarray) -> tuple[np.ndarray, list[str]]:
    scans = np.asarray(scan_matrix, dtype=float)

    front_indices = list(range(0, 45)) + list(range(315, scans.shape[1]))
    back_indices = list(range(135, 225))
    left_indices = list(range(45, 135))
    right_indices = list(range(225, 315))

    feature_blocks = [
        scans,
        np.mean(scans, axis=1).reshape(-1, 1),
        np.std(scans, axis=1).reshape(-1, 1),
        np.min(scans, axis=1).reshape(-1, 1),
        np.max(scans, axis=1).reshape(-1, 1),
        np.median(scans, axis=1).reshape(-1, 1),
        np.min(scans[:, front_indices], axis=1).reshape(-1, 1),
        np.min(scans[:, back_indices], axis=1).reshape(-1, 1),
        np.min(scans[:, left_indices], axis=1).reshape(-1, 1),
        np.min(scans[:, right_indices], axis=1).reshape(-1, 1),
    ]

    feature_names = scan_column_names(scans.shape[1]) + [
        "mean_distance",
        "std_distance",
        "min_distance",
        "max_distance",
        "median_distance",
        "front_min",
        "back_min",
        "left_min",
        "right_min",
    ]

    return np.hstack(feature_blocks), feature_names


def split_xy(
    dataset: pd.DataFrame,
    scan_count: int = DEFAULT_SCAN_COUNT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scan_cols = scan_column_names(scan_count)
    X = dataset[scan_cols].to_numpy(dtype=float)
    linear_x = dataset["linear_x"].to_numpy(dtype=float)
    y = dataset["angular_z"].to_numpy(dtype=float)
    return X, linear_x, y

