"""Ablate a prior-five third-down matchup feature in quarter logistic WP models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.train_wp_market_by_quarter import QUARTER_BUCKETS, evaluate_predictions
from src.wp.data import (
    TEAM_THIRD_DOWN_FEATURES,
    WP_FEATURES,
    load_wp_frame_from_sqlite,
)
from src.wp.training import (
    SeasonSplit,
    fit_model,
    make_logistic_baseline,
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
        "--output", type=Path, default=Path("reports/wp_quarter_third_down.json")
    )
    return parser.parse_args()


def fit_routed_logistic(partitions, features):
    predictions = {
        "validation": np.full(len(partitions["validation"]), np.nan),
        "test": np.full(len(partitions["test"]), np.nan),
    }
    quarter_rows = {}
    for quarter, quarter_filter in QUARTER_BUCKETS.items():
        train_mask = quarter_filter(partitions["train"])
        model = make_logistic_baseline(features)
        fit_model(model, partitions["train"].loc[train_mask], features)
        quarter_rows[quarter] = {"train": int(train_mask.sum())}
        for partition_name in ["validation", "test"]:
            mask = quarter_filter(partitions[partition_name]).to_numpy()
            predictions[partition_name][mask] = predict_probabilities(
                model, partitions[partition_name].loc[mask], features
            )
            quarter_rows[quarter][partition_name] = int(mask.sum())
    if any(np.isnan(values).any() for values in predictions.values()):
        raise ValueError("At least one play was not routed to a quarter model")
    return {
        "features": features,
        "quarter_rows": quarter_rows,
        "evaluations": evaluate_predictions(
            partitions["validation"],
            predictions["validation"],
            partitions["test"],
            predictions["test"],
        ),
    }


def main() -> None:
    args = parse_args()
    frame = load_wp_frame_from_sqlite(
        args.database,
        start_season=args.start_season,
        end_season=max(args.test_seasons),
        include_third_down=True,
    )
    partitions = split_frame(
        frame,
        SeasonSplit(
            train_through=args.train_through,
            validation_season=args.validation_season,
            test_seasons=tuple(args.test_seasons),
        ),
    )
    challenger_features = [*WP_FEATURES, *TEAM_THIRD_DOWN_FEATURES]
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_quarter_logistic_third_down_ablation",
        "feature_definition": (
            "possession offense conversions / attempts over five prior games minus "
            "opponent defense conversions allowed / attempts over five prior games"
        ),
        "eligibility": "both teams have five prior current-season games",
        "split": {
            "start_season": args.start_season,
            "train_through": args.train_through,
            "validation_season": args.validation_season,
            "test_seasons": args.test_seasons,
        },
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": {
            "quarter_logistic_base": fit_routed_logistic(partitions, WP_FEATURES),
            "quarter_logistic_third_down": fit_routed_logistic(
                partitions, challenger_features
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
