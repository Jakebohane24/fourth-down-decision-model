"""Test adjacent short-specialist gates at 1, 2, and 3 yards to go."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from scripts.train_go_logistic_ydstogo_split import (
    evaluate,
    hybrid_predictions,
    make_target,
)
from scripts.train_go_three_class import THREE_CLASSES
from src.go_model.data import GO_MARKET_FEATURES, load_go_frame_from_sqlite
from src.go_model.training import OneStageLogistic
from src.wp.training import SeasonSplit, split_frame


CUTOFFS = [1.0, 2.0, 3.0]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/go_logistic_ydstogo_sensitivity.json"),
    )
    return parser.parse_args()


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
    reports = {}
    training_rows = {}
    for cutoff in CUTOFFS:
        short_train = partitions["train"].loc[
            partitions["train"]["ydstogo"].le(cutoff)
        ]
        specialist = OneStageLogistic(GO_MARKET_FEATURES, THREE_CLASSES).fit(
            short_train
        )
        name = f"specialist_through_{int(cutoff)}_yards"
        training_rows[name] = len(short_train)
        reports[name] = {}
        for partition_name in ["validation", "test"]:
            partition = partitions[partition_name]
            reports[name][partition_name] = evaluate(
                partition,
                hybrid_predictions(specialist, global_model, partition, cutoff),
                cutoff,
            )
        reports[name]["test_by_season"] = {}
        for season, partition in partitions["test"].groupby("season"):
            reports[name]["test_by_season"][str(int(season))] = evaluate(
                partition,
                hybrid_predictions(specialist, global_model, partition, cutoff),
                cutoff,
            )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_logistic_ydstogo_gate_sensitivity",
        "routing": "specialist at or below cutoff; global logistic above cutoff",
        "global_training_rows": len(partitions["train"]),
        "specialist_training_rows": training_rows,
        "models": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
