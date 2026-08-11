"""Train the top-level fail, non-TD conversion, and touchdown go model."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


THREE_CLASSES = ["failed", "converted_non_touchdown", "touchdown"]
THREE_CLASS_CONVERTED = {"converted_non_touchdown", "touchdown"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_three_class.json")
    )
    return parser.parse_args()


def evaluate(model, partitions):
    model.fit(partitions["train"])

    def metrics(frame):
        return outcome_metrics(
            frame,
            model.predict_proba(frame),
            THREE_CLASSES,
            THREE_CLASS_CONVERTED,
        )

    evaluations = {
        "validation": metrics(partitions["validation"]),
        "test": metrics(partitions["test"]),
        "test_by_season": {},
    }
    for season, frame in partitions["test"].groupby("season"):
        evaluations["test_by_season"][str(int(season))] = metrics(frame)
    return evaluations


def main():
    args = parse_args()
    frame = load_go_frame_from_sqlite(
        args.database, start_season=2016, end_season=2025
    )
    original_outcomes = frame["outcome_class"].copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = (
        "converted_non_touchdown"
    )
    # The original taxonomy uses nflverse's touchdown indicator.
    frame.loc[original_outcomes.eq("touchdown"), "outcome_class"] = "touchdown"

    partitions = split_frame(
        frame,
        SeasonSplit(
            train_through=2022,
            validation_season=2023,
            test_seasons=(2024, 2025),
        ),
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_three_class",
        "features": GO_MARKET_FEATURES,
        "outcome_classes": THREE_CLASSES,
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {
            "logistic": evaluate(
                OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES), partitions
            ),
            "xgboost": evaluate(
                OneStageBoosted("xgboost", GO_MARKET_FEATURES, THREE_CLASSES),
                partitions,
            ),
            "catboost": evaluate(
                OneStageBoosted("catboost", GO_MARKET_FEATURES, THREE_CLASSES),
                partitions,
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
