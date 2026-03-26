from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

from .preprocessing import (
    DEFAULT_SCAN_COUNT,
    clean_scan_matrix,
    concatenate_with_mirror_augmentation,
    engineer_features,
    load_lidar_dataset,
    split_xy,
)


@dataclass(frozen=True)
class ModelMetrics:
    name: str
    train_mae: float
    val_mae: float
    test_mae: float
    train_rmse: float
    val_rmse: float
    test_rmse: float
    train_r2: float
    val_r2: float
    test_r2: float


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _evaluate_model(name, model, X_train, X_val, X_test, y_train, y_val, y_test):
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    metrics = ModelMetrics(
        name=name,
        train_mae=float(mean_absolute_error(y_train, train_pred)),
        val_mae=float(mean_absolute_error(y_val, val_pred)),
        test_mae=float(mean_absolute_error(y_test, test_pred)),
        train_rmse=_rmse(y_train, train_pred),
        val_rmse=_rmse(y_val, val_pred),
        test_rmse=_rmse(y_test, test_pred),
        train_r2=float(r2_score(y_train, train_pred)),
        val_r2=float(r2_score(y_val, val_pred)),
        test_r2=float(r2_score(y_test, test_pred)),
    )
    return model, metrics


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_original_random_forest(
    dataset_path: str | Path,
    output_model_path: str | Path,
    report_path: str | Path | None = None,
    scan_count: int = DEFAULT_SCAN_COUNT,
    k_features: int = 30,
) -> dict:
    dataset = load_lidar_dataset(dataset_path, scan_count=scan_count)
    augmented = concatenate_with_mirror_augmentation(dataset, scan_count=scan_count)

    X_raw, _, y = split_xy(augmented, scan_count=scan_count)
    X_clean = clean_scan_matrix(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y,
        test_size=0.25,
        random_state=40,
    )

    selector = SelectKBest(score_func=f_regression, k=min(k_features, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train_selected, y_train)
    y_pred = model.predict(X_test_selected)

    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": _rmse(y_test, y_pred),
        "r2": float(r2_score(y_test, y_pred)),
    }
    selected_indices = selector.get_support(indices=True).tolist()

    bundle = {
        "pipeline_type": "baseline_kbest_rf",
        "model_name": "Random Forest + SelectKBest",
        "scan_count": scan_count,
        "model": model,
        "selector": selector,
        "selected_feature_indices": selected_indices,
        "metrics": metrics,
        "training_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "dataset_path": str(Path(dataset_path)),
        "notes": (
            "This matches the original lidar_robotcar baseline closely: "
            "zero-value cleanup, mirrored augmentation, SelectKBest(k=30), "
            "and RandomForestRegressor(n_estimators=200)."
        ),
    }

    output_model_path = Path(output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_model_path)

    if report_path is not None:
        _write_json(
            Path(report_path),
            {
                "model_path": str(output_model_path),
                "metrics": metrics,
                "selected_feature_indices": selected_indices,
                "training_samples": bundle["training_samples"],
                "test_samples": bundle["test_samples"],
            },
        )

    return bundle


def _candidate_models() -> dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.01, max_iter=5000),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
        ),
        "Neural Network": MLPRegressor(
            hidden_layer_sizes=(100, 50),
            max_iter=700,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
        ),
        "Support Vector Regression": SVR(kernel="rbf", C=1.0, gamma="scale"),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250,
            random_state=42,
            n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
    }


def _tuning_grids() -> dict[str, dict]:
    return {
        "Gradient Boosting": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [4, 6],
            "subsample": [0.8],
        },
        "Random Forest": {
            "n_estimators": [100, 200],
            "max_depth": [10, None],
            "min_samples_split": [2],
            "min_samples_leaf": [1, 2],
        },
        "Extra Trees": {
            "n_estimators": [150, 250],
            "max_depth": [10, None],
            "min_samples_split": [2],
            "min_samples_leaf": [1, 2],
        },
    }


def train_enhanced_regressors(
    dataset_path: str | Path,
    output_model_path: str | Path,
    report_directory: str | Path,
    scan_count: int = DEFAULT_SCAN_COUNT,
    tune_top_models: bool = False,
) -> dict:
    dataset = load_lidar_dataset(dataset_path, scan_count=scan_count)
    augmented = concatenate_with_mirror_augmentation(dataset, scan_count=scan_count)

    X_raw, _, y = split_xy(augmented, scan_count=scan_count)
    X_clean = clean_scan_matrix(X_raw)
    X_engineered, feature_names = engineer_features(X_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X_engineered,
        y,
        test_size=0.20,
        random_state=42,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    results: list[ModelMetrics] = []
    fitted_models: dict[str, object] = {}
    for name, model in _candidate_models().items():
        fitted_model, metrics = _evaluate_model(
            name,
            model,
            X_train_scaled,
            X_val_scaled,
            X_test_scaled,
            y_train,
            y_val,
            y_test,
        )
        fitted_models[name] = fitted_model
        results.append(metrics)

    results.sort(key=lambda item: (item.val_r2, item.test_r2), reverse=True)

    tuned_models = {}
    if tune_top_models:
        tuning_grids = _tuning_grids()
        for candidate in results[:2]:
            if candidate.name not in tuning_grids:
                continue
            grid_search = GridSearchCV(
                estimator=clone(_candidate_models()[candidate.name]),
                param_grid=tuning_grids[candidate.name],
                cv=5,
                n_jobs=1,
                scoring="r2",
            )
            grid_search.fit(X_train_scaled, y_train)
            tuned_name = f"{candidate.name} (Tuned)"
            tuned_model, tuned_metrics = _evaluate_model(
                tuned_name,
                grid_search.best_estimator_,
                X_train_scaled,
                X_val_scaled,
                X_test_scaled,
                y_train,
                y_val,
                y_test,
            )
            tuned_models[tuned_name] = {
                "model": tuned_model,
                "metrics": tuned_metrics,
                "best_params": grid_search.best_params_,
                "cv_best_r2": float(grid_search.best_score_),
            }
            results.append(tuned_metrics)

        results.sort(key=lambda item: (item.val_r2, item.test_r2), reverse=True)
    best_selection = results[0]

    if best_selection.name in tuned_models:
        selected_model = tuned_models[best_selection.name]["model"]
        selected_params = tuned_models[best_selection.name]["best_params"]
        cv_best_r2 = tuned_models[best_selection.name]["cv_best_r2"]
    else:
        selected_model = fitted_models[best_selection.name]
        selected_params = None
        cv_best_r2 = None

    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    final_scaler = RobustScaler()
    X_fit_scaled = final_scaler.fit_transform(X_fit)
    X_test_final = final_scaler.transform(X_test)

    final_model = clone(selected_model)
    final_model.fit(X_fit_scaled, y_fit)
    final_test_pred = final_model.predict(X_test_final)
    final_test_metrics = {
        "test_mae": float(mean_absolute_error(y_test, final_test_pred)),
        "test_rmse": _rmse(y_test, final_test_pred),
        "test_r2": float(r2_score(y_test, final_test_pred)),
    }

    bundle = {
        "pipeline_type": "enhanced_regression",
        "model_name": best_selection.name,
        "model": final_model,
        "scaler": final_scaler,
        "scan_count": scan_count,
        "feature_names": feature_names,
        "selection_metrics": asdict(best_selection),
        "final_test_metrics": final_test_metrics,
        "best_params": selected_params,
        "cv_best_r2": cv_best_r2,
        "training_samples": int(X_fit.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "dataset_path": str(Path(dataset_path)),
        "notes": (
            "Enhanced pipeline inspired by the upstream GUI notebook: "
            "engineered 369-feature representation plus the original model "
            "family, with Extra Trees and HistGradientBoosting added."
        ),
    }

    output_model_path = Path(output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_model_path)

    result_rows = []
    for item in results:
        row = asdict(item)
        if item.name in tuned_models:
            row["best_params"] = json.dumps(tuned_models[item.name]["best_params"], sort_keys=True)
            row["cv_best_r2"] = tuned_models[item.name]["cv_best_r2"]
        else:
            row["best_params"] = ""
            row["cv_best_r2"] = ""
        result_rows.append(row)

    report_directory = Path(report_directory)
    _write_json(
        report_directory / "enhanced_model_summary.json",
        {
            "best_model": best_selection.name,
            "saved_model_path": str(output_model_path),
            "selection_metrics": asdict(best_selection),
            "final_test_metrics": final_test_metrics,
            "best_params": selected_params,
            "cv_best_r2": cv_best_r2,
            "training_samples": bundle["training_samples"],
            "test_samples": bundle["test_samples"],
            "feature_count": len(feature_names),
        },
    )
    _write_csv(report_directory / "enhanced_model_comparison.csv", result_rows)

    return bundle
