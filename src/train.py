"""Train and compare the dengue forecasting models.

Baseline models (as proposed):
  * Linear Regression      - interpretable baseline
  * Random Forest          - non-linear ensemble
  * Gradient Boosting      - boosted trees
  * Naive (last week)      - reference: persistence forecast

Protocol
--------
* Strictly temporal split: fit before ``config.TEST_START`` (2025-01-01) and
  report metrics on 2025.
* Model selection happens *inside* training only: fit before
  ``config.VAL_START`` (2023-01-01), score 2023. The test set is scored once,
  after the configuration is frozen.
* Candidate target transforms: raw counts, ``log1p`` and region-relative
  scaling (target divided by the region's mean training count, multiplied
  back before scoring). Every candidate is scored in original case units.
* A small per-algorithm hyperparameter grid is searched on the same
  validation window. A second robustness check refits each selected
  configuration on data before 2019 / 2022 and scores those years.
* Predictions are clipped at zero: case counts cannot be negative.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config

TRANSFORMS = ("none", "log1p", "region_scaled")

# Candidate configurations, frozen before the test set is touched.
# ``params`` are passed to the estimator after the shared defaults.
CANDIDATES: dict[str, list[dict]] = {
    "linear_regression": [
        {"transform": "none", "params": {}},
        {"transform": "log1p", "params": {}},
        {"transform": "region_scaled", "params": {}},
    ],
    "random_forest": [
        # proposed baseline
        {"transform": "none", "params": {"n_estimators": 400, "min_samples_leaf": 2, "max_features": 0.6}},
        {"transform": "none", "params": {"n_estimators": 400, "min_samples_leaf": 4, "max_features": 0.4}},
        {"transform": "log1p", "params": {"n_estimators": 400, "min_samples_leaf": 4, "max_features": 0.3}},
        {"transform": "region_scaled", "params": {"n_estimators": 400, "min_samples_leaf": 4, "max_features": 0.4}},
    ],
    "gradient_boosting": [
        # proposed baseline
        {"transform": "none", "params": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 3}},
        {"transform": "none", "params": {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 4}},
        {"transform": "log1p", "params": {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 5}},
        {"transform": "region_scaled", "params": {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 4}},
    ],
}

# Expanding-window robustness folds for the selected configuration. The 2023
# fold is the primary selection window; 2019 and 2022 check stability.
FOLDS = [
    ("2019", "2019-01-01", "2020-01-01"),
    ("2022", "2022-01-01", "2023-01-01"),
    ("2023", config.VAL_START, config.TEST_START),
]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Non-finite values in metric inputs")
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / denom) if denom > 0 else float("nan")

    mask = y_true > 0
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100) if mask.any() else float("nan")
    smape_den = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.abs(err) / np.clip(smape_den, 1e-6, None)) * 100)
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
        "smape": round(smape, 2),
        "n_test": int(len(y_true)),
    }


# --------------------------------------------------------------------------
# Models and target transforms
# --------------------------------------------------------------------------
def build_model(name: str, params: dict):
    if name == "linear_regression":
        return Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression(**params))]
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_jobs=-1, random_state=config.RANDOM_STATE, **params
        )
    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            subsample=0.9, random_state=config.RANDOM_STATE, **params
        )
    raise ValueError(f"Unknown model: {name}")


def _region_scale(frame: pd.DataFrame) -> pd.Series:
    """Regional mean target, floored at 1 case, used by region-relative scaling."""
    scale = frame.groupby("region")[config.TARGET_COL].mean().astype(float)
    return scale.clip(lower=1.0)


def fit_transformed(name: str, params: dict, transform: str, frame: pd.DataFrame,
                    features: list[str]):
    """Fit one candidate; returns (estimator, region_scale_or_None)."""
    if transform not in TRANSFORMS:
        raise ValueError(f"Unknown target transform: {transform}")
    X = frame[features]
    y = frame[config.TARGET_COL].to_numpy(dtype=float)
    model = build_model(name, params)

    if transform == "log1p":
        model.fit(X, np.log1p(y))
        return model, None
    if transform == "region_scaled":
        scale = _region_scale(frame)
        model.fit(X, y / frame["region"].map(scale).to_numpy(dtype=float))
        return model, scale
    model.fit(X, y)
    return model, None


def predict_transformed(model, transform: str, scale: pd.Series | None,
                        frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Predict in original case units; counts are clipped at zero."""
    raw = model.predict(frame[features])
    if transform == "log1p":
        pred = np.expm1(raw)
    elif transform == "region_scaled":
        if scale is None:
            raise ValueError("region_scaled prediction requires the fitted scale")
        pred = raw * frame["region"].map(scale).to_numpy(dtype=float)
    else:
        pred = raw
    return np.clip(np.asarray(pred, dtype=float), 0.0, None)


def permutation_importance(model, transform: str, scale: pd.Series | None,
                           frame: pd.DataFrame, features: list[str],
                           n_repeats: int = 5) -> np.ndarray:
    """Validation-window permutation importance, in RMSE units.

    Coefficient magnitudes are unusable here: ``cases_roll4`` is the exact mean
    of ``cases_lag1..4``, so the linear design matrix is rank-deficient and its
    coefficients are numerically unstable (they cancel). Shuffling one column
    at a time and measuring the RMSE increase is scale-free and comparable
    across the three algorithms. Importance is clipped at zero and normalized
    to sum to one per model.
    """
    y = frame[config.TARGET_COL].to_numpy(dtype=float)
    rng = np.random.default_rng(config.RANDOM_STATE)
    work = frame.copy()

    def rmse(pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y - pred) ** 2)))

    baseline = rmse(predict_transformed(model, transform, scale, work, features))
    scores = np.zeros(len(features))
    for j, col in enumerate(features):
        original = work[col].to_numpy()
        deltas = []
        for _ in range(n_repeats):
            work[col] = rng.permutation(original)
            deltas.append(rmse(predict_transformed(model, transform, scale, work, features)) - baseline)
        work[col] = original
        scores[j] = max(float(np.mean(deltas)), 0.0)

    total = scores.sum()
    if total <= 0:
        raise SystemExit(f"Permutation importance all zero for {features[:3]}...")
    return scores / total


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def evaluate_candidates(feats: pd.DataFrame, features: list[str],
                        fit_before: str, eval_start: str, eval_end: str) -> list[dict]:
    core = feats[feats["date"] < fit_before]
    window = feats[(feats["date"] >= eval_start) & (feats["date"] < eval_end)]
    if core.empty or window.empty:
        raise SystemExit("Validation split produced an empty frame")

    records: list[dict] = []
    for name in config.MODEL_NAMES:
        for cand in CANDIDATES[name]:
            started = time.perf_counter()
            model, scale = fit_transformed(
                name, cand["params"], cand["transform"], core, features
            )
            pred = predict_transformed(
                model, cand["transform"], scale, window, features
            )
            elapsed = time.perf_counter() - started
            metrics = regression_metrics(window[config.TARGET_COL], pred)
            record = {
                "model": name,
                "transform": cand["transform"],
                "params": cand["params"],
                "val": metrics,
                "fit_seconds": round(elapsed, 2),
                "_model": model,
                "_scale": scale,
            }
            records.append(record)
            print(
                f"[val] {name:<18} {cand['transform']:<13} "
                f"RMSE={metrics['rmse']:8.2f}  MAE={metrics['mae']:7.2f}"
            )
    return records


def select_per_model(records: list[dict]) -> dict[str, dict]:
    """Lowest validation RMSE per algorithm; ties resolved by list order."""
    chosen: dict[str, dict] = {}
    for name in config.MODEL_NAMES:
        pool = [r for r in records if r["model"] == name]
        chosen[name] = min(pool, key=lambda r: r["val"]["rmse"])
    return chosen


def fold_robustness(feats: pd.DataFrame, features: list[str], chosen: dict[str, dict],
                    primary_year: str) -> dict[str, dict[str, float]]:
    """Refit each selected configuration on data before each fold and score it."""
    scores: dict[str, dict[str, float]] = {n: {} for n in config.MODEL_NAMES}
    for year, start, end in FOLDS:
        if year == primary_year:
            for name in config.MODEL_NAMES:
                scores[name][year] = chosen[name]["val"]["rmse"]
            continue
        core = feats[feats["date"] < start]
        window = feats[(feats["date"] >= start) & (feats["date"] < end)]
        for name, record in chosen.items():
            model, scale = fit_transformed(
                name, record["params"], record["transform"], core, features
            )
            pred = predict_transformed(model, record["transform"], scale, window, features)
            scores[name][year] = regression_metrics(window[config.TARGET_COL], pred)["rmse"]
    return scores


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    feats = pd.read_csv(config.FEATURES_CSV, parse_dates=["date"])
    feats = feats.sort_values(["date", "region"]).reset_index(drop=True)
    features = json.loads(config.FEATURE_COLUMNS_JSON.read_text())
    missing = [f for f in features if f not in feats.columns]
    if missing:
        raise SystemExit(f"Feature columns missing from features.csv: {missing}")

    train = feats[feats["date"] < config.TEST_START].reset_index(drop=True)
    test = feats[feats["date"] >= config.TEST_START].reset_index(drop=True).copy()
    if train.empty or test.empty:
        raise SystemExit("Split produced an empty train or test set")

    # ---- validation only (2023), never the test window -------------------
    records = evaluate_candidates(
        feats, features, config.VAL_START, config.VAL_START, config.TEST_START
    )
    chosen = select_per_model(records)
    folds = fold_robustness(feats, features, chosen, primary_year="2023")

    print("[val] selected configurations:")
    for name, record in chosen.items():
        print(
            f"      {name:<18} transform={record['transform']:<13} "
            f"params={record['params']}  RMSE={record['val']['rmse']:.2f}"
        )

    # ---- feature importance from the validation-fitted candidates --------
    val_window = feats[
        (feats["date"] >= config.VAL_START) & (feats["date"] < config.TEST_START)
    ]
    importances = []
    for name, record in chosen.items():
        scores = permutation_importance(
            record["_model"], record["transform"], record["_scale"], val_window, features
        )
        for feat, imp in zip(features, scores):
            importances.append({"model": name, "feature": feat, "importance": float(imp)})
        top = features[int(np.argmax(scores))]
        print(f"[importance] {name:<18} top feature={top}")

    # ---- refit on all pre-2024 data and score the test set once ----------
    y_test = test[config.TARGET_COL].to_numpy(dtype=float)

    predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict] = {}

    for name, record in chosen.items():
        started = time.perf_counter()
        model, scale = fit_transformed(
            name, record["params"], record["transform"], train, features
        )
        elapsed = time.perf_counter() - started
        pred = predict_transformed(model, record["transform"], scale, test, features)
        predictions[name] = pred
        metrics[name] = {**regression_metrics(y_test, pred), "train_seconds": round(elapsed, 2)}

        # Saved artifacts must predict in original case units because
        # src/forecast.py calls model.predict(...) directly.
        if record["transform"] != "none":
            raise SystemExit(
                f"Selected transform {record['transform']!r} for {name} cannot be "
                "persisted as a standalone estimator; wrap it before saving."
            )
        joblib.dump(model, config.MODEL_DIR / f"{name}.joblib")
        print(
            f"[test] {name:<18} MAE={metrics[name]['mae']:8.2f}  "
            f"RMSE={metrics[name]['rmse']:8.2f}  R2={metrics[name]['r2']:7.3f}"
        )

    # True persistence: repeat the last OBSERVED week (cases at origin t).
    # cases_lag1 is t-1 and would be stale by one week given the t+1 target;
    # `cases` is carried through the feature frame for exactly this use.
    naive = test["cases"].to_numpy(dtype=float)
    predictions["naive_last_week"] = np.clip(naive, 0.0, None)
    metrics["naive_last_week"] = {
        **regression_metrics(y_test, predictions["naive_last_week"]),
        "train_seconds": 0.0,
    }
    print(
        f"[test] {'naive_last_week':<18} MAE={metrics['naive_last_week']['mae']:8.2f}  "
        f"RMSE={metrics['naive_last_week']['rmse']:8.2f}  "
        f"R2={metrics['naive_last_week']['r2']:7.3f}"
    )

    # Selection is by validation RMSE only.
    best = min(config.MODEL_NAMES, key=lambda n: chosen[n]["val"]["rmse"])
    joblib.dump(joblib.load(config.MODEL_DIR / f"{best}.joblib"), config.BEST_MODEL_PATH)

    residual = y_test - predictions[best]
    q10, q90 = np.quantile(residual, config.INTERVAL_QUANTILES)

    per_region = {}
    for name in config.MODEL_NAMES:
        per_region[name] = {}
        pred_array = np.asarray(predictions[name])
        for region, idx in test.groupby("region").groups.items():
            per_region[name][region] = regression_metrics(
                test.loc[idx, config.TARGET_COL], pred_array[np.asarray(idx)]
            )
        if set(per_region[name]) != set(config.REGION_NAMES):
            raise SystemExit(f"per_region for {name} does not cover all 17 regions")

    # ---- artifacts -------------------------------------------------------
    preds = test[["region", "year", "week", "date", config.TARGET_COL]].rename(
        columns={config.TARGET_COL: "y_true"}
    )
    for name in config.MODEL_NAMES:
        preds[f"y_pred_{name}"] = predictions[name]
    preds["y_pred_naive_last_week"] = predictions["naive_last_week"]
    if preds[["y_true", *[f"y_pred_{n}" for n in predictions]]].isna().any().any():
        raise SystemExit("NaNs in test predictions")
    preds.to_csv(config.TEST_PREDICTIONS_CSV, index=False)

    pd.DataFrame(importances).to_csv(config.FEATURE_IMPORTANCE_CSV, index=False)

    candidates = [
        {
            "model": r["model"],
            "target_transform": r["transform"],
            "params": r["params"],
            "validation_rmse": r["val"]["rmse"],
            "validation_mae": r["val"]["mae"],
            "selected": r is chosen[r["model"]],
        }
        for r in records
    ]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": "weekly dengue cases one week after the forecast origin",
        "dataset": {
            "rows": int(feats.shape[0]),
            "regions": int(feats["region"].nunique()),
            "start": str(feats["date"].min().date()),
            "end": str(feats["date"].max().date()),
        },
        "split": {
            "train_end": str(train["date"].max().date()),
            "test_start": str(test["date"].min().date()),
            "test_end": str(test["date"].max().date()),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
        },
        "feature_count": len(features),
        "best_model": best,
        "models": metrics,
        "per_region": per_region,
        "residual_quantiles": {
            "q10": float(q10),
            "q90": float(q90),
            "model": best,
        },
        "naive_rmse_reduction_pct": round(
            (1 - metrics[best]["rmse"] / metrics["naive_last_week"]["rmse"]) * 100, 2
        ),
        "validation": {
            "protocol": (
                "Fit before 2023-01-01, score 2023. Robustness folds refit on data "
                "before 2019 and 2022 and score those years. The 2025 test "
                "window is never used for selection."
            ),
            "window": {
                "fit_before": config.VAL_START,
                "start": str(feats.loc[feats["date"] >= config.VAL_START, "date"].min().date()),
                "end": str(feats.loc[feats["date"] < config.TEST_START, "date"].max().date()),
                "rows": int(((feats["date"] >= config.VAL_START) & (feats["date"] < config.TEST_START)).sum()),
                "regions": int(feats.loc[feats["date"] >= config.VAL_START, "region"].nunique()),
            },
            "selection_rule": (
                "Per algorithm, keep the candidate with the lowest 2023 validation "
                "RMSE (mean fold RMSE used as a robustness check); best_model is the "
                "algorithm with the lowest 2023 validation RMSE."
            ),
            "models": {
                name: {
                    **chosen[name]["val"],
                    "target_transform": chosen[name]["transform"],
                    "params": chosen[name]["params"],
                }
                for name in config.MODEL_NAMES
            },
            "folds": folds,
            "mean_fold_rmse": {
                name: round(float(np.mean(list(folds[name].values()))), 3)
                for name in config.MODEL_NAMES
            },
            "candidates": candidates,
        },
    }
    config.METRICS_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[train] best_model={best} (validation RMSE {chosen[best]['val']['rmse']:.2f})")
    print(f"[train] artifacts -> {config.MODEL_DIR}")


if __name__ == "__main__":
    main()
