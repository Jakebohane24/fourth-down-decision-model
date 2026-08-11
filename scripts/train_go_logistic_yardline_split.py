"""Compare global logistic with two models split at training-set median yard line."""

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_logistic_yardline_split.json")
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


def evaluate(frame, probabilities, cutoff):
    near = frame["yardline_100"].le(cutoff).to_numpy()
    return {
        "all_plays": metrics(frame, probabilities),
        "closer_to_goal": metrics(frame.loc[near], probabilities[near]),
        "farther_from_goal": metrics(frame.loc[~near], probabilities[~near]),
    }


def routed_predictions(near_model, far_model, frame, cutoff):
    near = frame["yardline_100"].le(cutoff).to_numpy()
    probabilities = np.full((len(frame), len(THREE_CLASSES)), np.nan)
    probabilities[near] = near_model.predict_proba(frame.loc[near])
    probabilities[~near] = far_model.predict_proba(frame.loc[~near])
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
    cutoff = float(partitions["train"]["yardline_100"].median())
    near_train = partitions["train"].loc[
        partitions["train"]["yardline_100"].le(cutoff)
    ]
    far_train = partitions["train"].loc[
        partitions["train"]["yardline_100"].gt(cutoff)
    ]
    global_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(
        partitions["train"]
    )
    near_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(near_train)
    far_model = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(far_train)

    reports = {"global_logistic": {}, "yardline_split_logistic": {}}
    for partition_name in ["validation", "test"]:
        partition = partitions[partition_name]
        reports["global_logistic"][partition_name] = evaluate(
            partition, global_model.predict_proba(partition), cutoff
        )
        reports["yardline_split_logistic"][partition_name] = evaluate(
            partition,
            routed_predictions(near_model, far_model, partition, cutoff),
            cutoff,
        )
    for name in reports:
        reports[name]["test_by_season"] = {}
    for season, partition in partitions["test"].groupby("season"):
        key = str(int(season))
        reports["global_logistic"]["test_by_season"][key] = evaluate(
            partition, global_model.predict_proba(partition), cutoff
        )
        reports["yardline_split_logistic"]["test_by_season"][key] = evaluate(
            partition,
            routed_predictions(near_model, far_model, partition, cutoff),
            cutoff,
        )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_logistic_yardline_split",
        "cutoff_yardline_100": cutoff,
        "cutoff_selection": "median of 2016-2022 training attempts only",
        "regions": {
            "closer_to_goal": f"yardline_100 <= {cutoff:g}",
            "farther_from_goal": f"yardline_100 > {cutoff:g}",
        },
        "training_rows": {
            "global": len(partitions["train"]),
            "closer_to_goal": len(near_train),
            "farther_from_goal": len(far_train),
        },
        "models": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
