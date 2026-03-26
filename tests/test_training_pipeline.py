from pathlib import Path

import numpy as np
import pandas as pd

from robotics_auto_vehi_sim.ml.preprocessing import scan_column_names
from robotics_auto_vehi_sim.ml.training import train_original_random_forest


def test_original_training_pipeline_saves_bundle(tmp_path: Path):
    rows = []
    rng = np.random.default_rng(4)
    scan_cols = scan_column_names()

    for _ in range(120):
        scan = rng.uniform(0.5, 5.0, size=360)
        scan[rng.integers(0, 360)] = 0.0
        angular_z = float(np.clip((np.mean(scan[0:45]) - np.mean(scan[315:360])) * 0.15, -1.0, 1.0))
        row = dict(zip(scan_cols, np.round(scan, 4)))
        row["linear_x"] = 0.3
        row["angular_z"] = angular_z
        rows.append(row)

    dataset_path = tmp_path / "tiny_dataset.csv"
    pd.DataFrame(rows).to_csv(dataset_path, index=False)

    model_path = tmp_path / "baseline.joblib"
    report_path = tmp_path / "baseline.json"

    bundle = train_original_random_forest(dataset_path, model_path, report_path)

    assert model_path.exists()
    assert report_path.exists()
    assert bundle["pipeline_type"] == "baseline_kbest_rf"
    assert len(bundle["selected_feature_indices"]) == 30

