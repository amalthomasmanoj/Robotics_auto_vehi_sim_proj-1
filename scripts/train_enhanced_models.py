#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robotics_auto_vehi_sim.ml.training import train_enhanced_regressors


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the enhanced multi-model regression stack.")
    parser.add_argument("--dataset", required=True, help="Path to CSV dataset.")
    parser.add_argument(
        "--model-out",
        default="artifacts/models/enhanced_best_model.joblib",
        help="Where to save the best model bundle.",
    )
    parser.add_argument(
        "--report-dir",
        default="artifacts/reports",
        help="Directory for CSV and JSON training summaries.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Also run small grid searches on the top models.",
    )
    args = parser.parse_args()

    bundle = train_enhanced_regressors(
        dataset_path=args.dataset,
        output_model_path=args.model_out,
        report_directory=args.report_dir,
        tune_top_models=args.tune,
    )
    print("Saved enhanced bundle:", args.model_out)
    print("Selected model:", bundle["model_name"])
    print("Final test R2:", round(bundle["final_test_metrics"]["test_r2"], 4))


if __name__ == "__main__":
    main()
