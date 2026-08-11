"""Train and evaluate an experimental first-half halftime-margin model."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite


FEATURES = [*WP_FEATURES, "score_time_to_half", "field_position_time_to_half"]
CATEGORICAL = ["qtr", "down", "goal_to_go", "home_possession"]


def add_halftime_targets(frame: pd.DataFrame, database: Path) -> pd.DataFrame:
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    halftime = pd.read_sql_query(
        """SELECT game_id,
        MAX(CASE WHEN qtr <= 2 THEN total_home_score END) halftime_home_score,
        MAX(CASE WHEN qtr <= 2 THEN total_away_score END) halftime_away_score
        FROM nfl_data_1 GROUP BY game_id""",
        connection,
    )
    connection.close()
    result = frame.loc[frame["qtr"].le(2)].merge(halftime, on="game_id", how="inner")
    home_margin = result["halftime_home_score"] - result["halftime_away_score"]
    result["halftime_score_differential"] = np.where(
        result["home_possession"].eq(1), home_margin, -home_margin,
    )
    result["score_time_to_half"] = (
        result["score_differential"] * result["half_seconds_remaining"]
    )
    result["field_position_time_to_half"] = (
        result["yardline_100"] * result["half_seconds_remaining"]
    )
    return result.dropna(subset=["halftime_score_differential"])


def ridge_model() -> Pipeline:
    numeric = [feature for feature in FEATURES if feature not in CATEGORICAL]
    return Pipeline([
        ("preprocess", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])),
        ("model", Ridge(alpha=10.0)),
    ])


def boosted_model() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=450, max_depth=4,
        learning_rate=.04, subsample=.85, colsample_bytree=.9,
        min_child_weight=20, reg_lambda=10, random_state=24, n_jobs=8,
    )


def metrics(frame: pd.DataFrame, predictions: np.ndarray) -> dict:
    target = frame["halftime_score_differential"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    return {
        "rows": len(frame),
        "mae": float(mean_absolute_error(target, predictions, sample_weight=weights)),
        "rmse": float(np.sqrt(mean_squared_error(target, predictions, sample_weight=weights))),
        "mean_actual_margin": float(np.average(target, weights=weights)),
        "mean_predicted_margin": float(np.average(predictions, weights=weights)),
    }


def evaluate_subsets(frame: pd.DataFrame, predictions: np.ndarray) -> dict:
    masks = {
        "all_first_half": np.ones(len(frame), dtype=bool),
        "q2": frame["qtr"].eq(2).to_numpy(),
        "final_two_minutes_q2": (
            frame["qtr"].eq(2) & frame["half_seconds_remaining"].le(120)
        ).to_numpy(),
        "final_30_seconds_q2": (
            frame["qtr"].eq(2) & frame["half_seconds_remaining"].le(30)
        ).to_numpy(),
    }
    return {
        name: metrics(frame.loc[mask], predictions[mask])
        for name, mask in masks.items() if mask.sum() > 1
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--report", type=Path, default=Path("reports/halftime_margin_model.json"))
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/halftime_margin_model.joblib"))
    args = parser.parse_args()

    frame = add_halftime_targets(
        load_wp_frame_from_sqlite(args.database, start_season=2016, end_season=2025),
        args.database,
    )
    train = frame.loc[frame["season"].le(2022)]
    validation = frame.loc[frame["season"].eq(2023)]
    test = frame.loc[frame["season"].isin([2024, 2025])]
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "target": "possession-team halftime score differential",
        "training_seasons": "2016-2022",
        "validation_season": 2023,
        "test_seasons": "2024-2025",
        "features": FEATURES,
        "models": {},
    }
    specifications = {"ridge": ridge_model(), "xgboost": boosted_model()}
    for name, model in specifications.items():
        fit_kwargs = {"model__sample_weight": train["game_weight"]} if name == "ridge" else {
            "sample_weight": train["game_weight"]
        }
        model.fit(train[FEATURES], train["halftime_score_differential"], **fit_kwargs)
        report["models"][name] = {
            "validation": evaluate_subsets(validation, model.predict(validation[FEATURES])),
            "test": evaluate_subsets(test, model.predict(test[FEATURES])),
        }
    for partition_name, partition in {"validation": validation, "test": test}.items():
        report.setdefault("baselines", {})[partition_name] = evaluate_subsets(
            partition, partition["score_differential"].to_numpy(),
        )

    # Ridge won every validation slice, including the late-Q2 situations this
    # experiment is intended to improve, so refit that specification.
    production = ridge_model().fit(
        frame[FEATURES], frame["halftime_score_differential"],
        model__sample_weight=frame["game_weight"],
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    joblib.dump(
        {"model": production, "model_name": "ridge", "features": FEATURES},
        args.artifact,
    )
    print(json.dumps(report, indent=2))
    print(f"Saved experimental artifact to {args.artifact}")


if __name__ == "__main__":
    main()
