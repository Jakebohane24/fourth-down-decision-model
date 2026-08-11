"""Measure the value of spread and total separately by game half."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.evaluation import probability_metrics
from src.wp.training import (
    SeasonSplit,
    fit_model,
    make_logistic_baseline,
    make_xgboost_baseline,
    predict_probabilities,
    split_frame,
)


MARKET_FEATURES = ["possession_spread", "pregame_total"]
NO_MARKET_FEATURES = [
    feature for feature in WP_FEATURES if feature not in MARKET_FEATURES
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_market_by_half.json")
    )
    return parser.parse_args()


def metrics_for(model, features, partition):
    probabilities = predict_probabilities(model, partition, features)
    return probability_metrics(
        partition["possession_team_won"].to_numpy(),
        probabilities,
        sample_weight=partition["game_weight"].to_numpy(),
    )


def evaluate(name, model, features, partitions):
    fit_model(model, partitions["train"], features)
    evaluations = {
        "validation": metrics_for(model, features, partitions["validation"]),
        "test": metrics_for(model, features, partitions["test"]),
        "test_by_season": {},
    }
    for season, partition in partitions["test"].groupby("season"):
        evaluations["test_by_season"][str(int(season))] = metrics_for(
            model, features, partition
        )
    return {"model": name, "features": features, "evaluations": evaluations}


def main() -> None:
    args = parse_args()
    frame = load_wp_frame_from_sqlite(
        args.database,
        start_season=args.start_season,
        end_season=max(args.test_seasons),
    )
    split = SeasonSplit(
        train_through=args.train_through,
        validation_season=args.validation_season,
        test_seasons=tuple(args.test_seasons),
    )
    half_filters = {
        "first_half": frame["qtr"].le(2),
        "second_half_and_overtime": frame["qtr"].ge(3),
    }
    half_reports = {}
    for half_name, mask in half_filters.items():
        partitions = split_frame(frame.loc[mask].copy(), split)
        specifications = [
            ("logistic_without_market", make_logistic_baseline(NO_MARKET_FEATURES), NO_MARKET_FEATURES),
            ("logistic_with_market", make_logistic_baseline(WP_FEATURES), WP_FEATURES),
            ("xgboost_without_market", make_xgboost_baseline(), NO_MARKET_FEATURES),
            ("xgboost_with_market", make_xgboost_baseline(), WP_FEATURES),
        ]
        half_reports[half_name] = {
            "partition_rows": {
                name: len(value) for name, value in partitions.items()
            },
            "models": [
                evaluate(name, model, features, partitions)
                for name, model, features in specifications
            ],
        }

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_market_ablation_by_half",
        "market_features": MARKET_FEATURES,
        "method": "separate model fits for each half; overtime included with second half",
        "split": {
            "start_season": args.start_season,
            "train_through": args.train_through,
            "validation_season": args.validation_season,
            "test_seasons": args.test_seasons,
        },
        "halves": half_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
