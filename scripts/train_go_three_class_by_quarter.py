"""Compare global and quarter-routed three-class go logistic models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.train_go_three_class import THREE_CLASSES, THREE_CLASS_CONVERTED
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


QUARTERS = {
    "q1": lambda frame: frame["qtr"].eq(1),
    "q2": lambda frame: frame["qtr"].eq(2),
    "q3": lambda frame: frame["qtr"].eq(3),
    "q4_and_overtime": lambda frame: frame["qtr"].ge(4),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_three_class_by_quarter.json")
    )
    return parser.parse_args()


def make_target(frame):
    original = frame["outcome_class"].copy()
    frame = frame.copy()
    frame["outcome_class"] = "failed"
    frame.loc[frame["converted"].eq(1), "outcome_class"] = "converted_non_touchdown"
    frame.loc[original.eq("touchdown"), "outcome_class"] = "touchdown"
    return frame


def metrics(frame, probabilities):
    return outcome_metrics(
        frame, probabilities, THREE_CLASSES, THREE_CLASS_CONVERTED
    )


def evaluate(frame, probabilities):
    report = {"all_plays": metrics(frame, probabilities), "by_quarter": {}}
    for name, quarter_filter in QUARTERS.items():
        mask = quarter_filter(frame).to_numpy()
        report["by_quarter"][name] = metrics(frame.loc[mask], probabilities[mask])
    return report


def routed_predictions(models, frame):
    probabilities = np.full((len(frame), len(THREE_CLASSES)), np.nan)
    for name, quarter_filter in QUARTERS.items():
        mask = quarter_filter(frame).to_numpy()
        probabilities[mask] = models[name].predict_proba(frame.loc[mask])
    if np.isnan(probabilities).any():
        raise ValueError("At least one attempt was not routed to a quarter model")
    return probabilities


def main():
    args = parse_args()
    frame = make_target(
        load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    )
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025)),
    )
    global_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(
        partitions["train"]
    )
    quarter_models = {}
    training_rows = {}
    for name, quarter_filter in QUARTERS.items():
        quarter_train = partitions["train"].loc[quarter_filter(partitions["train"])]
        training_rows[name] = len(quarter_train)
        quarter_models[name] = OneStageLogistic(
            GO_MARKET_FEATURES, THREE_CLASSES
        ).fit(quarter_train)

    reports = {"global_logistic": {}, "quarter_routed_logistic": {}}
    for partition_name in ["validation", "test"]:
        partition = partitions[partition_name]
        reports["global_logistic"][partition_name] = evaluate(
            partition, global_model.predict_proba(partition)
        )
        reports["quarter_routed_logistic"][partition_name] = evaluate(
            partition, routed_predictions(quarter_models, partition)
        )
    for name in reports:
        reports[name]["test_by_season"] = {}
    for season, partition in partitions["test"].groupby("season"):
        key = str(int(season))
        reports["global_logistic"]["test_by_season"][key] = evaluate(
            partition, global_model.predict_proba(partition)
        )
        reports["quarter_routed_logistic"]["test_by_season"][key] = evaluate(
            partition, routed_predictions(quarter_models, partition)
        )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_three_class_quarter_split",
        "features": GO_MARKET_FEATURES,
        "training_rows": {"global": len(partitions["train"]), **training_rows},
        "models": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
