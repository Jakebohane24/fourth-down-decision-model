"""Compare conditional snap-to-whistle duration models for fourth-down attempts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


DURATION_CLASSES = ["seconds_1_3", "seconds_4_5", "seconds_6_7", "seconds_8_plus"]
YARDAGE_CLASSES = [
    "loss_5plus",
    "loss_1_4",
    "zero_gain",
    "positive_one_yard_short",
    "positive_2_3_yards_short",
    "positive_4plus_yards_short",
    "beyond_0_3",
    "beyond_4_7",
    "beyond_8_14",
    "beyond_15plus",
    "touchdown",
]
YARDAGE_CHUNK_FEATURES = [f"yardage_chunk_{name}" for name in YARDAGE_CLASSES]
DURATION_FEATURES = [
    *GO_MARKET_FEATURES,
    *YARDAGE_CHUNK_FEATURES,
]


def label_duration(frame):
    frame = frame.dropna(subset=["play_duration_seconds"]).copy()
    yards = frame["yards_gained"]
    shortfall = frame["ydstogo"] - yards
    beyond = yards - frame["ydstogo"]
    failed = frame["converted"].eq(0)
    converted_non_td = frame["converted"].eq(1) & frame["touchdown_result"].eq(0)
    touchdown = frame["touchdown_result"].eq(1)
    frame["yardage_chunk"] = np.select(
        [
            failed & yards.le(-5),
            failed & yards.between(-4, -1),
            failed & yards.eq(0),
            failed & yards.gt(0) & shortfall.eq(1),
            failed & yards.gt(0) & shortfall.between(2, 3),
            failed & yards.gt(0) & shortfall.ge(4),
            converted_non_td & beyond.le(3),
            converted_non_td & beyond.between(4, 7),
            converted_non_td & beyond.between(8, 14),
            converted_non_td & beyond.ge(15),
            touchdown,
        ],
        YARDAGE_CLASSES,
        default=None,
    )
    frame = frame.dropna(subset=["yardage_chunk"])
    for name, feature in zip(YARDAGE_CLASSES, YARDAGE_CHUNK_FEATURES):
        frame[feature] = frame["yardage_chunk"].eq(name).astype("int8")
    seconds = frame["play_duration_seconds"]
    frame["outcome_class"] = np.select(
        [seconds.le(3), seconds.le(5), seconds.le(7), seconds.gt(7)],
        DURATION_CLASSES,
        default=None,
    )
    return frame.dropna(subset=["outcome_class"])


def duration_metrics(frame, probabilities):
    target = frame["outcome_class"].to_numpy()
    weights = frame["game_weight"].to_numpy()
    positions = {name: index for index, name in enumerate(DURATION_CLASSES)}
    target_position = np.array([positions[name] for name in target])
    observed = np.clip(probabilities[np.arange(len(frame)), target_position], 1e-12, 1)
    one_hot = np.column_stack([target == name for name in DURATION_CLASSES]).astype(float)
    return {
        "rows": len(frame),
        "multiclass_log_loss": float(np.average(-np.log(observed), weights=weights)),
        "multiclass_brier": float(np.average(
            np.sum((probabilities - one_hot) ** 2, axis=1), weights=weights
        )),
        "class_rows": {name: int((target == name).sum()) for name in DURATION_CLASSES},
    }


def evaluate(model, partitions):
    model.fit(partitions["train"])
    return {
        "validation": duration_metrics(
            partitions["validation"], model.predict_proba(partitions["validation"])
        ),
        "test": duration_metrics(
            partitions["test"], model.predict_proba(partitions["test"])
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/go_duration.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    frame = label_duration(load_go_frame_from_sqlite(args.database))
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2023, validation_season=2024, test_seasons=(2025,)),
    )
    models = {
        "logistic": OneStageLogistic(DURATION_FEATURES, DURATION_CLASSES),
        "xgboost": OneStageBoosted("xgboost", DURATION_FEATURES, DURATION_CLASSES),
        "catboost": OneStageBoosted("catboost", DURATION_FEATURES, DURATION_CLASSES),
    }
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_conditional_go_duration",
        "duration_definition": "Elapsed real time from snap timestamp to end-of-play timestamp.",
        "coverage_note": "Reliable nflverse timestamp coverage begins in 2022.",
        "features": DURATION_FEATURES,
        "yardage_chunk_classes": YARDAGE_CLASSES,
        "duration_classes": DURATION_CLASSES,
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {name: evaluate(model, partitions) for name, model in models.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
