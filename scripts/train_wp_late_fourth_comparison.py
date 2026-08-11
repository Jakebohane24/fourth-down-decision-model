"""Compare base XGBoost and quarter logistic on the final two minutes of Q4."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--train-through", type=int, default=2022)
    parser.add_argument("--validation-season", type=int, default=2023)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_late_fourth_comparison.json")
    )
    return parser.parse_args()


def evaluate_slice(model, partition):
    late_fourth = partition.loc[
        partition["qtr"].eq(4) & partition["game_seconds_remaining"].le(120)
    ].copy()
    probabilities = predict_probabilities(model, late_fourth, WP_FEATURES)
    report = probability_metrics(
        late_fourth["possession_team_won"].to_numpy(),
        probabilities,
        sample_weight=late_fourth["game_weight"].to_numpy(),
    )
    report["prediction_min"] = float(probabilities.min())
    report["prediction_max"] = float(probabilities.max())
    report["predictions_below_1pct"] = int((probabilities < 0.01).sum())
    report["predictions_above_99pct"] = int((probabilities > 0.99).sum())
    return report


def evaluate_model(model, partitions):
    evaluations = {
        "validation": evaluate_slice(model, partitions["validation"]),
        "test": evaluate_slice(model, partitions["test"]),
        "test_by_season": {},
    }
    for season, partition in partitions["test"].groupby("season"):
        evaluations["test_by_season"][str(int(season))] = evaluate_slice(
            model, partition
        )
    return evaluations


def main() -> None:
    args = parse_args()
    frame = load_wp_frame_from_sqlite(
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

    xgboost = make_xgboost_baseline()
    fit_model(xgboost, partitions["train"], WP_FEATURES)
    logistic = make_logistic_baseline(WP_FEATURES)
    q4_train = partitions["train"].loc[partitions["train"]["qtr"].ge(4)]
    fit_model(logistic, q4_train, WP_FEATURES)

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_late_fourth_comparison",
        "evaluation_slice": "qtr == 4 and game_seconds_remaining <= 120",
        "features": WP_FEATURES,
        "split": {
            "start_season": args.start_season,
            "train_through": args.train_through,
            "validation_season": args.validation_season,
            "test_seasons": args.test_seasons,
        },
        "training_rows": {
            "base_xgboost": len(partitions["train"]),
            "q4_logistic": len(q4_train),
        },
        "models": {
            "base_xgboost": evaluate_model(xgboost, partitions),
            "q4_logistic": evaluate_model(logistic, partitions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
