"""Test prior-five performance versus spread as a WP feature."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.wp.data import (
    TEAM_SPREAD_FORM_FEATURES,
    WP_FEATURES,
    load_wp_frame_from_sqlite,
)
from src.wp.evaluation import probability_metrics
from src.wp.training import (
    SeasonSplit,
    fit_model,
    make_logistic_baseline,
    make_xgboost_baseline,
    predict_probabilities,
    split_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_spread_form.json")
    )
    return parser.parse_args()


def evaluate(name, model, features, partitions):
    fit_model(model, partitions["train"], features)
    evaluations = {}
    for partition_name in ["validation", "test"]:
        partition = partitions[partition_name]
        probabilities = predict_probabilities(model, partition, features)
        evaluations[partition_name] = probability_metrics(
            partition["possession_team_won"].to_numpy(),
            probabilities,
            sample_weight=partition["game_weight"].to_numpy(),
        )
    evaluations["test_by_season"] = {}
    for season, partition in partitions["test"].groupby("season"):
        probabilities = predict_probabilities(model, partition, features)
        evaluations["test_by_season"][str(int(season))] = probability_metrics(
            partition["possession_team_won"].to_numpy(),
            probabilities,
            sample_weight=partition["game_weight"].to_numpy(),
        )
    return {"model": name, "features": features, "evaluations": evaluations}


def main() -> None:
    args = parse_args()
    frame = load_wp_frame_from_sqlite(
        args.database,
        start_season=args.start_season,
        end_season=max(args.test_seasons),
        include_spread_form=True,
    )
    partitions = split_frame(
        frame,
        SeasonSplit(
            train_through=args.train_through,
            validation_season=args.validation_season,
            test_seasons=tuple(args.test_seasons),
        ),
    )
    challenger = [*WP_FEATURES, *TEAM_SPREAD_FORM_FEATURES]
    specifications = [
        ("logistic_base", make_logistic_baseline(WP_FEATURES), WP_FEATURES),
        ("logistic_spread_form", make_logistic_baseline(challenger), challenger),
        ("xgboost_base", make_xgboost_baseline(), WP_FEATURES),
        ("xgboost_spread_form", make_xgboost_baseline(), challenger),
    ]
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_prior5_spread_form",
        "feature_definition": (
            "possession prior-five mean points above spread minus opponent "
            "prior-five mean points above spread"
        ),
        "eligibility": "both teams have five prior current-season games",
        "split": {
            "start_season": args.start_season,
            "train_through": args.train_through,
            "validation_season": args.validation_season,
            "test_seasons": args.test_seasons,
        },
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": [
            evaluate(name, model, features, partitions)
            for name, model, features in specifications
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
