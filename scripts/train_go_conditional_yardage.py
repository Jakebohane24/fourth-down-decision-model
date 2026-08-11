"""Train conditional yardage distributions for failed and converted go attempts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


FAILURE_CLASSES = [
    "loss_5plus",
    "loss_1_4",
    "zero_gain",
    "positive_one_yard_short",
    "positive_2_3_yards_short",
    "positive_4plus_yards_short",
]
CONVERSION_CLASSES = [
    "beyond_0_3",
    "beyond_4_7",
    "beyond_8_14",
    "beyond_15plus",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_conditional_yardage.json")
    )
    return parser.parse_args()


def label_failure(frame):
    frame = frame.loc[frame["converted"].eq(0)].copy()
    yards = frame["yards_gained"]
    shortfall = frame["ydstogo"] - yards
    frame["outcome_class"] = np.select(
        [
            yards.le(-5),
            yards.between(-4, -1),
            yards.eq(0),
            yards.gt(0) & shortfall.eq(1),
            yards.gt(0) & shortfall.between(2, 3),
            yards.gt(0) & shortfall.ge(4),
        ],
        FAILURE_CLASSES,
        default=None,
    )
    frame["yardage_target"] = yards
    return frame.dropna(subset=["outcome_class", "yardage_target"])


def label_conversion(frame):
    frame = frame.loc[
        frame["converted"].eq(1) & ~frame["outcome_class"].eq("touchdown")
    ].copy()
    beyond = frame["yards_gained"] - frame["ydstogo"]
    frame["outcome_class"] = np.select(
        [beyond.le(3), beyond.le(7), beyond.le(14), beyond.ge(15)],
        CONVERSION_CLASSES,
        default=None,
    )
    frame["yardage_target"] = beyond
    return frame.dropna(subset=["outcome_class", "yardage_target"])


def probability_metrics(frame, probabilities, classes, representatives):
    target = frame["outcome_class"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    positions = {name: index for index, name in enumerate(classes)}
    target_positions = np.array([positions[name] for name in target])
    observed_probability = np.clip(
        probabilities[np.arange(len(frame)), target_positions], 1e-12, 1.0
    )
    one_hot = np.column_stack([target == name for name in classes]).astype(float)
    expected_yards = probabilities @ np.array([representatives[name] for name in classes])
    error = expected_yards - frame["yardage_target"].to_numpy()
    return {
        "rows": len(frame),
        "multiclass_log_loss": float(np.average(-np.log(observed_probability), weights=weights)),
        "multiclass_brier": float(
            np.average(np.sum((probabilities - one_hot) ** 2, axis=1), weights=weights)
        ),
        "expected_yards_mae": float(np.average(np.abs(error), weights=weights)),
        "expected_yards_rmse": float(np.sqrt(np.average(error**2, weights=weights))),
        "class_rows": {name: int((target == name).sum()) for name in classes},
    }


def representatives(train, classes):
    means = train.groupby("outcome_class")["yardage_target"].mean()
    return {name: float(means[name]) for name in classes}


def model(family, classes):
    if family == "logistic":
        return OneStageLogistic(GO_MARKET_FEATURES, classes)
    return OneStageBoosted(family, GO_MARKET_FEATURES, classes)


def evaluate_distribution(frame, classes):
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025)),
    )
    bin_representatives = representatives(partitions["train"], classes)
    models = {}
    for family in ["logistic", "xgboost", "catboost"]:
        fitted = model(family, classes).fit(partitions["train"])

        def metrics(partition):
            return probability_metrics(
                partition,
                fitted.predict_proba(partition),
                classes,
                bin_representatives,
            )

        models[family] = {
            "validation": metrics(partitions["validation"]),
            "test": metrics(partitions["test"]),
            "test_by_season": {},
        }
        for season, season_frame in partitions["test"].groupby("season"):
            models[family]["test_by_season"][str(int(season))] = metrics(season_frame)
    return {
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "bin_representative_yards": bin_representatives,
        "models": models,
    }


def main():
    args = parse_args()
    frame = load_go_frame_from_sqlite(
        args.database, start_season=2016, end_season=2025
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_conditional_yardage",
        "features": GO_MARKET_FEATURES,
        "failure_distribution": evaluate_distribution(
            label_failure(frame), FAILURE_CLASSES
        ),
        "non_touchdown_conversion_distribution": evaluate_distribution(
            label_conversion(frame), CONVERSION_CLASSES
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
