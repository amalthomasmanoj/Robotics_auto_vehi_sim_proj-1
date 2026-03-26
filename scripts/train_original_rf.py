#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robotics_auto_vehi_sim.ml.training import train_original_random_forest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the upstream-style baseline model.")
    parser.add_argument("--dataset", required=True, help="Path to CSV dataset.")
    parser.add_argument(
        "--model-out",
        default="artifacts/models/original_rf_bundle.joblib",
        help="Where to save the model bundle.",
    )
    parser.add_argument(
        "--report-out",
        default="artifacts/reports/original_rf_report.json",
        help="Where to save the JSON report.",
    )
    args = parser.parse_args()

    bundle = train_original_random_forest(
        dataset_path=args.dataset,
        output_model_path=args.model_out,
        report_path=args.report_out,
    )
    print("Saved baseline bundle:", args.model_out)
    print("Test R2:", round(bundle["metrics"]["r2"], 4))


if __name__ == "__main__":
    main()
