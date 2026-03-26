from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .preprocessing import engineer_features, interpolate_invalid_readings


def load_model_bundle(model_path: str | Path) -> dict:
    return joblib.load(Path(model_path))


def predict_angular_velocity(model_bundle: dict, scan_values: np.ndarray | list[float]) -> float:
    clean_scan = interpolate_invalid_readings(scan_values)
    model = model_bundle["model"]
    pipeline_type = model_bundle.get("pipeline_type")

    if pipeline_type == "baseline_kbest_rf":
        selector = model_bundle["selector"]
        prediction_input = selector.transform(clean_scan.reshape(1, -1))
    elif pipeline_type == "enhanced_regression":
        engineered, _ = engineer_features(clean_scan.reshape(1, -1))
        scaler = model_bundle.get("scaler")
        prediction_input = scaler.transform(engineered) if scaler is not None else engineered
    else:
        raise ValueError(f"Unsupported pipeline type: {pipeline_type}")

    prediction = model.predict(prediction_input)[0]
    return float(prediction)

