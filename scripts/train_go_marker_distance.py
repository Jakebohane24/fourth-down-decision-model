"""Compare raw yard line with distance from the line to gain to the goal."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from scripts.train_go_three_class import THREE_CLASSES, THREE_CLASS_CONVERTED
from src.go_model.data import (
    GO_MARKER_DISTANCE_FEATURES,
    GO_MARKET_FEATURES,
    load_go_frame_from_sqlite,
)
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_marker_distance.json")
    )
    return parser.parse_args()


def make_target(frame):
    original = frame["outcome_class"].copy()
    frame = frame.copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return frame


def evaluate(model, partitions):
    model.fit(partitions["train"])

    def metrics(frame):
        return outcome_metrics(
            frame, model.predict_proba(frame), THREE_CLASSES, THREE_CLASS_CONVERTED
        )

    report = {
        "validation": metrics(partitions["validation"]),
        "test": metrics(partitions["test"]),
        "test_by_season": {},
    }
    for season, frame in partitions["test"].groupby("season"):
        report["test_by_season"][str(int(season))] = metrics(frame)
    return report


def model(family, features):
    if family == "logistic":
        return OneStageLogistic(features, THREE_CLASSES)
    return OneStageBoosted(family, features, THREE_CLASSES)


def main():
    args = parse_args()
    frame = make_target(
        load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    )
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025)),
    )
    models = {}
    for family in ["logistic", "xgboost", "catboost"]:
        models[f"{family}_yardline"] = evaluate(
            model(family, GO_MARKET_FEATURES), partitions
        )
        models[f"{family}_marker_distance"] = evaluate(
            model(family, GO_MARKER_DISTANCE_FEATURES), partitions
        )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_marker_distance_ablation",
        "definition": "max(yardline_100 - ydstogo, 0)",
        "current_features": GO_MARKET_FEATURES,
        "challenger_features": GO_MARKER_DISTANCE_FEATURES,
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
