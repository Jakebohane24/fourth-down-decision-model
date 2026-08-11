"""Evaluate go-outcome models after folding turnovers into failed-yard classes."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.go_model.data import GO_MARKET_FEATURES, OUTCOME_CLASSES, load_go_frame_from_sqlite
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import OneStageBoosted
from src.wp.training import SeasonSplit, split_frame


NO_TURNOVER_CLASSES = [name for name in OUTCOME_CLASSES if name != "failed_turnover"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/go_no_turnover_class.json"))
    return parser.parse_args()


def evaluate(model, partitions):
    model.fit(partitions["train"])
    results = {}
    for name in ["validation", "test"]:
        results[name] = outcome_metrics(
            partitions[name], model.predict_proba(partitions[name]), NO_TURNOVER_CLASSES
        )
    results["test_by_season"] = {}
    for season, frame in partitions["test"].groupby("season"):
        results["test_by_season"][str(int(season))] = outcome_metrics(
            frame, model.predict_proba(frame), NO_TURNOVER_CLASSES
        )
    return results


def main():
    args = parse_args()
    frame = load_go_frame_from_sqlite(args.database, start_season=2016, end_season=2025)
    turnover = frame["outcome_class"].eq("failed_turnover")
    frame.loc[turnover & frame["yards_gained"].le(0), "outcome_class"] = "failed_nonpositive"
    frame.loc[turnover & frame["yards_gained"].gt(0), "outcome_class"] = "failed_positive"
    partitions = split_frame(
        frame,
        SeasonSplit(train_through=2022, validation_season=2023, test_seasons=(2024, 2025)),
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_no_turnover_class",
        "outcome_classes": NO_TURNOVER_CLASSES,
        "turnover_policy": (
            "fold into failed_nonpositive when recorded gain <= 0; otherwise "
            "fold into failed_positive"
        ),
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {
            family: evaluate(
                OneStageBoosted(
                    family, GO_MARKET_FEATURES, outcome_classes=NO_TURNOVER_CLASSES
                ),
                partitions,
            )
            for family in ["xgboost", "catboost"]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
