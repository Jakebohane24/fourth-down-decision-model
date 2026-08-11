"""Compare quarter-routed market WP models with one full-game market model."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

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


QUARTER_BUCKETS = {
    "q1": lambda frame: frame["qtr"].eq(1),
    "q2": lambda frame: frame["qtr"].eq(2),
    "q3": lambda frame: frame["qtr"].eq(3),
    # Overtime is intentionally routed to the fourth-quarter model. There are too
    # few overtime games to fit a stable independent model, and this preserves all
    # evaluation rows for a fair comparison with the full-game baseline.
    "q4_and_overtime": lambda frame: frame["qtr"].ge(4),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_market_by_quarter.json")
    )
    return parser.parse_args()


def model_factory(model_family: str):
    if model_family == "logistic":
        return make_logistic_baseline(WP_FEATURES)
    if model_family == "xgboost":
        return make_xgboost_baseline()
    raise ValueError(f"Unknown model family: {model_family}")


def metrics(partition: pd.DataFrame, probabilities: np.ndarray) -> dict:
    return probability_metrics(
        partition["possession_team_won"].to_numpy(),
        probabilities,
        sample_weight=partition["game_weight"].to_numpy(),
    )


def evaluate_predictions(
    validation: pd.DataFrame,
    validation_probabilities: np.ndarray,
    test: pd.DataFrame,
    test_probabilities: np.ndarray,
) -> dict:
    evaluations = {
        "validation": metrics(validation, validation_probabilities),
        "test": metrics(test, test_probabilities),
        "test_by_season": {},
    }
    for season in sorted(test["season"].unique()):
        mask = test["season"].eq(season).to_numpy()
        evaluations["test_by_season"][str(int(season))] = metrics(
            test.loc[mask], test_probabilities[mask]
        )
    return evaluations


def fit_and_evaluate_family(model_family: str, partitions: dict[str, pd.DataFrame]):
    global_model = model_factory(model_family)
    fit_model(global_model, partitions["train"], WP_FEATURES)
    global_validation = predict_probabilities(
        global_model, partitions["validation"], WP_FEATURES
    )
    global_test = predict_probabilities(global_model, partitions["test"], WP_FEATURES)

    baseline_quarter_reports = {}
    for bucket_name, bucket_filter in QUARTER_BUCKETS.items():
        validation_mask = bucket_filter(partitions["validation"]).to_numpy()
        test_mask = bucket_filter(partitions["test"]).to_numpy()
        baseline_quarter_reports[bucket_name] = {
            "validation": metrics(
                partitions["validation"].loc[validation_mask],
                global_validation[validation_mask],
            ),
            "test": metrics(
                partitions["test"].loc[test_mask], global_test[test_mask]
            ),
        }

    routed_validation = np.full(len(partitions["validation"]), np.nan)
    routed_test = np.full(len(partitions["test"]), np.nan)
    quarter_reports = {}

    for bucket_name, bucket_filter in QUARTER_BUCKETS.items():
        train_mask = bucket_filter(partitions["train"])
        validation_mask = bucket_filter(partitions["validation"])
        test_mask = bucket_filter(partitions["test"])
        quarter_model = model_factory(model_family)
        fit_model(quarter_model, partitions["train"].loc[train_mask], WP_FEATURES)

        validation_predictions = predict_probabilities(
            quarter_model, partitions["validation"].loc[validation_mask], WP_FEATURES
        )
        test_predictions = predict_probabilities(
            quarter_model, partitions["test"].loc[test_mask], WP_FEATURES
        )
        routed_validation[validation_mask.to_numpy()] = validation_predictions
        routed_test[test_mask.to_numpy()] = test_predictions
        quarter_reports[bucket_name] = {
            "rows": {
                "train": int(train_mask.sum()),
                "validation": int(validation_mask.sum()),
                "test": int(test_mask.sum()),
            },
            "validation": metrics(
                partitions["validation"].loc[validation_mask], validation_predictions
            ),
            "test": metrics(partitions["test"].loc[test_mask], test_predictions),
        }

    if np.isnan(routed_validation).any() or np.isnan(routed_test).any():
        raise ValueError("At least one play was not routed to a quarter model")

    return {
        "model_family": model_family,
        "full_game_baseline": evaluate_predictions(
            partitions["validation"],
            global_validation,
            partitions["test"],
            global_test,
        ),
        "full_game_baseline_by_quarter": baseline_quarter_reports,
        "quarter_routed": evaluate_predictions(
            partitions["validation"],
            routed_validation,
            partitions["test"],
            routed_test,
        ),
        "quarter_models": quarter_reports,
    }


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
    partitions = split_frame(frame, split)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_quarter_routing_comparison",
        "features": WP_FEATURES,
        "market_features": ["possession_spread", "pregame_total"],
        "method": (
            "separate Q1, Q2, Q3, and Q4 models with every play routed to its "
            "quarter model; overtime routes to Q4; baseline is one full-game model"
        ),
        "split": {
            "start_season": args.start_season,
            "train_through": args.train_through,
            "validation_season": args.validation_season,
            "test_seasons": args.test_seasons,
        },
        "partition_rows": {name: len(value) for name, value in partitions.items()},
        "models": [
            fit_and_evaluate_family("logistic", partitions),
            fit_and_evaluate_family("xgboost", partitions),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
