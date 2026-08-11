"""Compare one-stage and two-stage situational go-outcome logistic models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.go_model.data import (
    GO_FEATURES,
    GO_MARKET_FEATURES,
    OUTCOME_CLASSES,
    load_go_frame_from_sqlite,
)
from src.go_model.evaluation import outcome_metrics
from src.go_model.training import (
    OneStageBoosted,
    OneStageLogistic,
    TwoStageBoosted,
    TwoStageLogistic,
)
from src.wp.training import SeasonSplit, split_frame


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/go_architecture_baseline.json")
    )
    return parser.parse_args()


def evaluate(model, partitions):
    model.fit(partitions["train"])
    report = {}
    for name in ["validation", "test"]:
        report[name] = outcome_metrics(
            partitions[name], model.predict_proba(partitions[name])
        )
    report["test_by_season"] = {}
    for season, frame in partitions["test"].groupby("season"):
        report["test_by_season"][str(int(season))] = outcome_metrics(
            frame, model.predict_proba(frame)
        )
    return report


def main():
    args = parse_args()
    frame = load_go_frame_from_sqlite(
        args.database,
        start_season=args.start_season,
        end_season=max(args.test_seasons),
    )
    partitions = split_frame(
        frame,
        SeasonSplit(
            train_through=args.train_through,
            validation_season=args.validation_season,
            test_seasons=tuple(args.test_seasons),
        ),
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_go_architecture_baseline",
        "base_features": GO_FEATURES,
        "market_features": ["possession_spread", "pregame_total"],
        "outcome_classes": OUTCOME_CLASSES,
        "outcome_definition": {
            "converted_short": "converted, non-TD, <=3 yards beyond line to gain",
            "converted_medium": "converted, non-TD, 4-14 yards beyond line to gain",
            "converted_long": "converted, non-TD, >=15 yards beyond line to gain",
        },
        "selection_bias_warning": (
            "trained only on observed fourth-down attempts; not a causal estimate "
            "for all fourth-down situations"
        ),
        "split": {
            "train_through": args.train_through,
            "validation_season": args.validation_season,
            "test_seasons": args.test_seasons,
        },
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {
            "one_stage_logistic": evaluate(OneStageLogistic(), partitions),
            "two_stage_logistic": evaluate(TwoStageLogistic(), partitions),
            "one_stage_logistic_market": evaluate(
                OneStageLogistic(GO_MARKET_FEATURES), partitions
            ),
            "two_stage_logistic_market": evaluate(
                TwoStageLogistic(GO_MARKET_FEATURES), partitions
            ),
            "one_stage_xgboost_market": evaluate(
                OneStageBoosted("xgboost", GO_MARKET_FEATURES), partitions
            ),
            "two_stage_xgboost_market": evaluate(
                TwoStageBoosted("xgboost", GO_MARKET_FEATURES), partitions
            ),
            "one_stage_catboost_market": evaluate(
                OneStageBoosted("catboost", GO_MARKET_FEATURES), partitions
            ),
            "two_stage_catboost_market": evaluate(
                TwoStageBoosted("catboost", GO_MARKET_FEATURES), partitions
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
