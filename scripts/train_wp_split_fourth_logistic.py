"""Compare one Q4 logistic WP model with early/late Q4 logistic models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.wp.data import WP_FEATURES, load_wp_frame_from_sqlite
from src.wp.evaluation import probability_metrics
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
    parser.add_argument("--cutoff-seconds", type=int, default=120)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wp_split_fourth_logistic.json")
    )
    return parser.parse_args()


def metrics(frame, probabilities):
    return probability_metrics(
        frame["possession_team_won"].to_numpy(),
        probabilities,
        sample_weight=frame["game_weight"].to_numpy(),
    )


def evaluate(frame, probabilities, cutoff):
    early = frame["game_seconds_remaining"].gt(cutoff).to_numpy()
    late = ~early
    report = {
        "all_q4": metrics(frame, probabilities),
        "early_q4": metrics(frame.loc[early], probabilities[early]),
        "late_q4": metrics(frame.loc[late], probabilities[late]),
    }
    return report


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
    q4 = {
        name: partition.loc[partition["qtr"].eq(4)].copy()
        for name, partition in partitions.items()
    }

    single = make_logistic_baseline(WP_FEATURES)
    fit_model(single, q4["train"], WP_FEATURES)
    early_train = q4["train"].loc[
        q4["train"]["game_seconds_remaining"].gt(args.cutoff_seconds)
    ]
    late_train = q4["train"].loc[
        q4["train"]["game_seconds_remaining"].le(args.cutoff_seconds)
    ]
    early_model = make_logistic_baseline(WP_FEATURES)
    late_model = make_logistic_baseline(WP_FEATURES)
    fit_model(early_model, early_train, WP_FEATURES)
    fit_model(late_model, late_train, WP_FEATURES)

    model_reports = {"single_q4_logistic": {}, "split_q4_logistic": {}}
    for partition_name in ["validation", "test"]:
        partition = q4[partition_name]
        single_predictions = predict_probabilities(single, partition, WP_FEATURES)
        split_predictions = np.full(len(partition), np.nan)
        early = partition["game_seconds_remaining"].gt(args.cutoff_seconds).to_numpy()
        split_predictions[early] = predict_probabilities(
            early_model, partition.loc[early], WP_FEATURES
        )
        split_predictions[~early] = predict_probabilities(
            late_model, partition.loc[~early], WP_FEATURES
        )
        model_reports["single_q4_logistic"][partition_name] = evaluate(
            partition, single_predictions, args.cutoff_seconds
        )
        model_reports["split_q4_logistic"][partition_name] = evaluate(
            partition, split_predictions, args.cutoff_seconds
        )

    for model_name in model_reports:
        model_reports[model_name]["test_by_season"] = {}
    for season, partition in q4["test"].groupby("season"):
        single_predictions = predict_probabilities(single, partition, WP_FEATURES)
        early = partition["game_seconds_remaining"].gt(args.cutoff_seconds).to_numpy()
        split_predictions = np.full(len(partition), np.nan)
        split_predictions[early] = predict_probabilities(
            early_model, partition.loc[early], WP_FEATURES
        )
        split_predictions[~early] = predict_probabilities(
            late_model, partition.loc[~early], WP_FEATURES
        )
        key = str(int(season))
        model_reports["single_q4_logistic"]["test_by_season"][key] = evaluate(
            partition, single_predictions, args.cutoff_seconds
        )
        model_reports["split_q4_logistic"]["test_by_season"][key] = evaluate(
            partition, split_predictions, args.cutoff_seconds
        )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "status": "development_split_q4_logistic",
        "cutoff_seconds": args.cutoff_seconds,
        "scope": "regulation fourth quarter only; overtime excluded",
        "features": WP_FEATURES,
        "training_rows": {
            "single_q4": len(q4["train"]),
            "early_q4": len(early_train),
            "late_q4": len(late_train),
        },
        "models": model_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
